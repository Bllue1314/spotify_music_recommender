import numpy as np
import pytest
from src.preprocessing.features import build_features
from src.recommender.engine import SpotifyRecommender

def test_recommender_excludes_query_and_ranks(tiny_tracks):
    audio, *_ = build_features(tiny_tracks)
    labels = np.array([0, 0, 1, 1, 0, 1])
    tracks = tiny_tracks.copy(); tracks["cluster_label"] = labels
    rec = SpotifyRecommender(tracks, audio, labels)
    result = rec.recommend("Alpha", top_n=2)
    assert len(result) == 2
    assert "Alpha" not in result.track_name.tolist()
    assert result["rank"].tolist() == [1, 2]
    assert result.cosine_similarity.is_monotonic_decreasing

def test_missing_track_raises(tiny_tracks):
    audio, *_ = build_features(tiny_tracks)
    rec = SpotifyRecommender(tiny_tracks, audio, np.array([0, 0, 1, 1, 0, 1]))
    with pytest.raises(ValueError): rec.recommend("not in catalog")
