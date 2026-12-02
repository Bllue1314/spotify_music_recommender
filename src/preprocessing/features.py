"""Feature engineering consistent with notebook 02."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from src.data.cleaning import AUDIO_FEATURES

DEFAULT_LOG_FEATURES = ["duration_ms", "speechiness", "instrumentalness", "liveness"]


def build_features(df: pd.DataFrame, genre_weight: float = 0.3, log_features=None):
    if not 0 <= genre_weight:
        raise ValueError("genre_weight must be non-negative")
    missing = [c for c in AUDIO_FEATURES if c not in df]
    if missing:
        raise ValueError(f"Missing audio features: {missing}")
    log_features = DEFAULT_LOG_FEATURES if log_features is None else list(log_features)
    x = df[AUDIO_FEATURES].astype(float).copy()
    if (x < 0).any().any() and set(log_features) & set(x.columns):
        for col in set(log_features) & set(x.columns):
            if (x[col] < 0).any():
                raise ValueError(f"log1p requires non-negative values: {col}")
    for col in log_features:
        if col in x:
            x[col] = np.log1p(x[col])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    index = df["track_id"].values if "track_id" in df else df.index
    audio = pd.DataFrame(scaled, columns=AUDIO_FEATURES, index=index)
    genre_source = df.get("genres", df.get("track_genre", pd.Series("", index=df.index))).fillna("").astype(str)
    if "genres" in df:
        genre_lists = genre_source.str.split("|")
    else:
        genre_lists = genre_source.str.split("|")
    mlb = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(genre_lists)
    genre_cols = [f"genre_{g}" for g in mlb.classes_]
    genre_df = pd.DataFrame(genre_matrix, columns=genre_cols, index=index, dtype=np.float32)
    combined = pd.concat([audio, genre_df * genre_weight], axis=1)
    metadata = {"audio_features": AUDIO_FEATURES, "log1p_features": log_features,
                "genre_columns": genre_cols, "genre_weight": genre_weight}
    return audio, combined, scaler, metadata
