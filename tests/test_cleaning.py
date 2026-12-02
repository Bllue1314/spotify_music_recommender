import pandas as pd
import pytest
from src.data.cleaning import clean_spotify_data

def test_cleaning_requires_expected_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        clean_spotify_data(pd.DataFrame({"track_id": ["x"]}))
