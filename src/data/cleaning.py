"""Data cleaning functions consistent with notebook 01."""
import pandas as pd

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]


def clean_spotify_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Spotify rows and consolidate genre labels per track/name-artist."""
    df = raw.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    required = ["track_id", "track_name", "artists", "track_genre", "popularity", *AUDIO_FEATURES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df.dropna(subset=["track_id", "track_name", "artists", *AUDIO_FEATURES]).copy()
    df = df[(df["tempo"] > 0) & (df["time_signature"] > 0) & (df["duration_ms"] > 30_000)].copy()
    genres_by_id = df.groupby("track_id")["track_genre"].apply(lambda s: sorted(set(s))).rename("genres_list").reset_index()
    df = df.sort_values("popularity", ascending=False).drop_duplicates("track_id").merge(genres_by_id, on="track_id", how="left")
    key = ["track_name", "artists"]
    genres_union = df.groupby(key)["genres_list"].apply(lambda s: sorted({g for items in s for g in items})).rename("genres_union").reset_index()
    df = df.sort_values("popularity", ascending=False).drop_duplicates(key).drop(columns="genres_list").merge(genres_union, on=key, how="left")
    df["genres"] = df["genres_union"].apply(lambda values: "|".join(values))
    df["n_genres"] = df["genres_union"].apply(len)
    df = df.drop(columns="genres_union").reset_index(drop=True)
    if "track_id" in df and df["track_id"].duplicated().any():
        # The notebook asserts unique track IDs after the name/artist consolidation.
        raise ValueError("track_id is not unique after cleaning; inspect duplicate source records")
    return df
