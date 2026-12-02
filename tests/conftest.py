import numpy as np
import pandas as pd
import pytest

@pytest.fixture
def tiny_tracks():
    return pd.DataFrame({
        "track_id": ["t1", "t2", "t3", "t4", "t5", "t6"],
        "track_name": ["Alpha", "Alpha Two", "Beta", "Gamma", "Delta", "Epsilon"],
        "artists": ["Artist A", "Artist B", "Artist C", "Artist D", "Artist E", "Artist F"],
        "track_genre": ["pop"] * 6,
        "genres": ["pop"] * 6,
        "popularity": [90, 80, 70, 60, 50, 40],
        "danceability": [0.9, 0.85, 0.2, 0.25, 0.5, 0.55],
        "energy": [0.9, 0.8, 0.2, 0.3, 0.5, 0.6],
        "loudness": [-4, -5, -20, -18, -10, -9],
        "speechiness": [0.05, 0.06, 0.2, 0.18, 0.1, 0.11],
        "acousticness": [0.1, 0.15, 0.9, 0.8, 0.4, 0.35],
        "instrumentalness": [0.0, 0.0, 0.1, 0.05, 0.0, 0.0],
        "liveness": [0.1, 0.12, 0.2, 0.22, 0.15, 0.16],
        "valence": [0.9, 0.8, 0.2, 0.25, 0.5, 0.55],
        "tempo": [120, 118, 80, 85, 100, 105],
        "duration_ms": [200000, 210000, 180000, 190000, 205000, 215000],
    })
