from src.preprocessing.features import build_features
from src.model.clustering import train_kmeans

def test_kmeans_returns_expected_labels(tiny_tracks):
    audio, *_ = build_features(tiny_tracks)
    model, labels = train_kmeans(audio, n_clusters=2, n_init=2, random_state=42)
    assert len(labels) == len(tiny_tracks)
    assert set(labels) == {0, 1}
    assert model.n_clusters == 2
