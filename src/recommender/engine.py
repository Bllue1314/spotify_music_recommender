"""Two-stage (KMeans cluster -> cosine similarity) recommender."""
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

class SpotifyRecommender:
    def __init__(self, tracks: pd.DataFrame, features: pd.DataFrame, labels, cluster_names=None):
        if len(tracks) != len(features) or len(tracks) != len(labels):
            raise ValueError("tracks, features and labels must have the same number of rows")
        if "track_id" in tracks and not np.array_equal(tracks["track_id"].to_numpy(), features.index.to_numpy()):
            raise ValueError("Track order mismatch between metadata and feature matrix")
        self.tracks = tracks.reset_index(drop=True)
        self.labels = np.asarray(labels)
        self.cluster_names = cluster_names or {}
        self.normalized = normalize(features.to_numpy(dtype=np.float32), norm="l2")
        self.cluster_indices = {int(c): np.flatnonzero(self.labels == c) for c in np.unique(self.labels)}

    def search_tracks(self, keyword: str, top: int = 10):
        if top < 1: raise ValueError("top must be >= 1")
        mask = self.tracks["track_name"].astype(str).str.contains(re.escape(keyword), case=False, na=False)
        cols = [c for c in ["track_id", "track_name", "artists", "track_genre", "popularity", "cluster_label", "cluster_name"] if c in self.tracks]
        return self.tracks.loc[mask, cols].sort_values("popularity", ascending=False).head(top)

    def find_track_index(self, track_name: str, artist: str | None = None) -> int:
        names = self.tracks["track_name"].astype(str).str.lower()
        mask = names.eq(track_name.strip().lower())
        if not mask.any(): mask = names.str.contains(re.escape(track_name.strip().lower()), na=False)
        if artist:
            mask &= self.tracks["artists"].astype(str).str.lower().str.contains(re.escape(artist.strip().lower()), na=False)
        matches = np.flatnonzero(mask.to_numpy())
        if not len(matches): raise ValueError(f"Song not found: {track_name}" + (f" - {artist}" if artist else ""))
        popularity = self.tracks.iloc[matches].get("popularity", pd.Series(0, index=matches)).fillna(0).to_numpy()
        return int(matches[np.argmax(popularity)])

    def top_n_indices(self, query_index: int, top_n: int = 10, same_cluster: bool = True):
        if not 0 <= query_index < len(self.tracks): raise IndexError("query_index out of range")
        if top_n < 1: raise ValueError("top_n must be >= 1")
        pool = self.cluster_indices[int(self.labels[query_index])] if same_cluster else np.arange(len(self.tracks))
        if same_cluster and len(pool) - 1 < top_n: pool = np.arange(len(self.tracks))
        pool = pool[pool != query_index]
        sims = self.normalized[pool] @ self.normalized[query_index]
        order = np.argsort(-sims)[:top_n]
        return pool[order], sims[order]

    def recommend(self, track_name: str, artist: str | None = None, top_n: int = 10,
                  same_cluster: bool = True, max_per_artist: int | None = None):
        if max_per_artist is not None and max_per_artist < 1: raise ValueError("max_per_artist must be >= 1")
        q = self.find_track_index(track_name, artist)
        fetch_n = min(len(self.tracks) - 1, top_n * 10) if max_per_artist else top_n
        idx, sims = self.top_n_indices(q, fetch_n, same_cluster)
        if max_per_artist:
            counts, kept = {}, []
            for i, score in zip(idx, sims):
                primary = str(self.tracks.iloc[i]["artists"]).split(";")[0].strip().lower()
                if counts.get(primary, 0) < max_per_artist:
                    kept.append((i, score)); counts[primary] = counts.get(primary, 0) + 1
                if len(kept) >= top_n: break
            idx = np.array([x[0] for x in kept], dtype=int); sims = np.array([x[1] for x in kept])
        cols = [c for c in ["track_id", "track_name", "artists", "track_genre", "popularity", "cluster_label", "cluster_name"] if c in self.tracks]
        out = self.tracks.iloc[idx][cols].copy().reset_index(drop=True)
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out["cosine_similarity"] = sims
        return out
