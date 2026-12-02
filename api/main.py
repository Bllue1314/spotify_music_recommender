"""HTTP API for the Spotify Music Recommender.

Run from the project root with:
    python -m uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.recommender.engine import SpotifyRecommender

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SPOTIFY_DATA_DIR", PROJECT_ROOT / "data"))
MODEL_DIR = Path(os.getenv("SPOTIFY_MODEL_DIR", PROJECT_ROOT / "models"))


class RecommendationRequest(BaseModel):
    track_name: str = Field(..., min_length=1, description="Tên bài hát có trong catalog")
    artist: str | None = Field(default=None, description="Nghệ sĩ để phân biệt bài trùng tên")
    top_n: int = Field(default=10, ge=1, le=50, description="Số bài hát muốn nhận, từ 1 đến 50")
    same_cluster: bool = Field(default=True, description="Chỉ tìm trong cùng cụm; tự mở rộng nếu cụm không đủ ứng viên")
    max_per_artist: int | None = Field(default=None, ge=1, le=20, description="Giới hạn số bài mỗi nghệ sĩ")


class TrackSearchResponse(BaseModel):
    count: int
    results: list[dict[str, Any]]


class RecommendationResponse(BaseModel):
    query: dict[str, Any]
    count: int
    recommendations: list[dict[str, Any]]
    method: str = "KMeans cluster + Cosine Similarity"


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert pandas values (including NumPy scalars/NaN) to JSON-safe values."""
    clean = frame.astype(object).where(pd.notna(frame), None)
    return clean.to_dict(orient="records")


def load_recommender() -> SpotifyRecommender:
    """Load the existing catalog and precomputed feature matrix; no training occurs."""
    tracks_path = DATA_DIR / "clustered_spotify.csv"
    features_path = DATA_DIR / "processed_features.csv"
    cluster_names_path = MODEL_DIR / "cluster_names.json"
    for path in (tracks_path, features_path, cluster_names_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}. Run notebooks 01–03 first or restore the project artifacts."
            )

    tracks = pd.read_csv(tracks_path)
    features = pd.read_csv(features_path, index_col=0)
    with cluster_names_path.open("r", encoding="utf-8") as file:
        cluster_metadata = json.load(file)

    if "cluster_label" not in tracks.columns:
        raise ValueError("clustered_spotify.csv is missing the 'cluster_label' column")
    return SpotifyRecommender(
        tracks=tracks,
        features=features,
        labels=tracks["cluster_label"].to_numpy(),
        cluster_names=cluster_metadata.get("names", {}),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = load_recommender()
    yield
    app.state.recommender = None


app = FastAPI(
    title="Spotify Music Recommender API",
    description=(
        "API gợi ý bài hát dựa trên KMeans clustering và Cosine Similarity. "
        "Chỉ hỗ trợ bài hát đã có trong catalog hiện tại."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_recommender() -> SpotifyRecommender:
    recommender = getattr(app.state, "recommender", None)
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommender is not ready")
    return recommender


@app.get("/", tags=["General"])
def root():
    return {
        "message": "Spotify Music Recommender API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
def health():
    recommender = get_recommender()
    return {
        "status": "ok",
        "catalog_size": len(recommender.tracks),
        "number_of_clusters": len(recommender.cluster_indices),
    }


@app.get("/api/v1/tracks/search", response_model=TrackSearchResponse, tags=["Tracks"])
def search_tracks(
    q: str = Query(..., min_length=1, description="Từ khóa trong tên bài hát"),
    limit: int = Query(default=10, ge=1, le=50),
):
    recommender = get_recommender()
    results = recommender.search_tracks(q, top=limit)
    return {"count": len(results), "results": _json_records(results)}


@app.get("/api/v1/tracks/{track_name}", tags=["Tracks"])
def get_track(
    track_name: str,
    artist: str | None = Query(default=None, description="Nghệ sĩ, nếu cần phân biệt bài trùng tên"),
):
    recommender = get_recommender()
    try:
        index = recommender.find_track_index(track_name, artist)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    row = recommender.tracks.iloc[index]
    return _json_records(pd.DataFrame([row]))[0]


@app.post(
    "/api/v1/recommendations",
    response_model=RecommendationResponse,
    tags=["Recommendations"],
)
def recommend(request: RecommendationRequest):
    recommender = get_recommender()
    try:
        query_index = recommender.find_track_index(request.track_name, request.artist)
        query_track = recommender.tracks.iloc[query_index]
        recommendations = recommender.recommend(
            track_name=request.track_name,
            artist=request.artist,
            top_n=request.top_n,
            same_cluster=request.same_cluster,
            max_per_artist=request.max_per_artist,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (IndexError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    query_fields = [c for c in ("track_id", "track_name", "artists", "track_genre", "cluster_label", "cluster_name") if c in query_track.index]
    return {
        "query": _json_records(pd.DataFrame([query_track[query_fields]]))[0],
        "count": len(recommendations),
        "recommendations": _json_records(recommendations),
    }


@app.get("/api/v1/clusters", tags=["Catalog"])
def list_clusters():
    recommender = get_recommender()
    names = recommender.cluster_names
    result = []
    for cluster_id, indices in sorted(recommender.cluster_indices.items()):
        result.append({
            "cluster_id": int(cluster_id),
            "cluster_name": names.get(str(cluster_id), names.get(cluster_id)),
            "track_count": int(len(indices)),
        })
    return {"count": len(result), "clusters": result}
