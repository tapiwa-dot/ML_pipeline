import os
import pandas as pd
from src.data.versioned_dataset import load_data

def test_load_data_creates_csv():
    data = load_data(version="test_v1")
    assert isinstance(data, pd.DataFrame)
    assert "target" in data.columns
    assert os.path.exists("data/test_v1/iris.csv")
    assert len(data) > 0
    