"""KMeans training and persistence."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def train_kmeans(features: pd.DataFrame, n_clusters: int = 8, n_init: int = 20, random_state: int = 42):
    if len(features) <= n_clusters:
        raise ValueError("Number of rows must be greater than n_clusters")
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    labels = model.fit_predict(features.to_numpy(dtype=np.float64))
    return model, labels


def save_model_artifacts(model, scaler, feature_metadata: dict, model_dir: str | Path, random_state: int = 42):
    folder = Path(model_dir); folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "kmeans_model.joblib")
    joblib.dump(scaler, folder / "scaler.joblib")
    (folder / "feature_columns.json").write_text(json.dumps({**feature_metadata, "random_state": random_state}, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"algorithm": "KMeans", "n_clusters": int(model.n_clusters), "n_features_in": int(model.n_features_in_), "random_state": random_state}
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
