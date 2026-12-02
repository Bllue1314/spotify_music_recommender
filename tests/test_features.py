from src.preprocessing.features import build_features

def test_feature_builder_keeps_row_order_and_finite_values(tiny_tracks):
    audio, combined, scaler, meta = build_features(tiny_tracks)
    assert list(audio.index) == tiny_tracks.track_id.tolist()
    assert audio.shape == (len(tiny_tracks), 10)
    assert combined.shape[0] == len(tiny_tracks)
    assert audio.notna().all().all()
    assert meta["genre_weight"] == 0.3
