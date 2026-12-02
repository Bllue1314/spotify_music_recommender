"""Run the reproducible core pipeline from the raw CSV dataset."""
from pathlib import Path
import json
import sys
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cleaning import clean_spotify_data
from src.preprocessing.features import build_features
from src.model.clustering import train_kmeans, save_model_artifacts


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    data_dir = ROOT / config["paths"]["data_dir"]
    model_dir = ROOT / config["paths"]["model_dir"]
    raw_path = data_dir / "dataset.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    print("[1/4] Loading and cleaning raw data...")
    clean = clean_spotify_data(pd.read_csv(raw_path))
    clean.to_csv(data_dir / "cleaned_spotify.csv", index=False)
    print(f"      {len(clean):,} tracks after cleaning")
    print("[2/4] Building features...")
    audio, combined, scaler, feature_meta = build_features(
        clean, genre_weight=config["preprocessing"]["genre_weight"],
        log_features=config["preprocessing"]["log1p_features"])
    audio.to_csv(data_dir / "processed_features.csv")
    combined.to_csv(data_dir / "processed_features_with_genre.csv")
    print(f"      Audio feature matrix: {audio.shape}; audio + genre: {combined.shape}")
    print("[3/4] Training KMeans...")
    cc = config["clustering"]
    model, labels = train_kmeans(audio, cc["n_clusters"], cc["n_init"], cc["random_state"])
    clustered = clean.copy()
    clustered["cluster_label"] = labels
    clustered.to_csv(data_dir / "clustered_spotify.csv", index=False)
    save_model_artifacts(model, scaler, feature_meta, model_dir, cc["random_state"])
    # New cluster assignments invalidate old human-readable cluster descriptions.
    names = {str(i): f"Cluster {i} (cần profiling lại)" for i in range(cc["n_clusters"])}
    (model_dir / "cluster_names.json").write_text(
        json.dumps({"k": cc["n_clusters"], "names": names}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("[4/4] Pipeline completed.")
    print(f"      Model: KMeans(k={cc['n_clusters']}); inertia={model.inertia_:,.2f}")
    print("      Generated: cleaned_spotify.csv, processed_features.csv, processed_features_with_genre.csv, clustered_spotify.csv and model artifacts")
    print("Note: this script retrains KMeans with config.yaml settings; it does not reproduce notebook evaluation charts or the notebook's K-selection/stability analysis.")

if __name__ == "__main__":
    main()
