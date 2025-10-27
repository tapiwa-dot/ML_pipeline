import pandas as pd
from src.features.transformers import transform_features

def test_transform_features_returns_scaled_data():
    data = pd.DataFrame({
        "sepal lenght (cm)": [5.1, 4.9, 6.7],
        "sepal width (cm)": [3.5, 3.0, 3.1],
        "petal length (cm)": [1.4, 1.4, 4.7],
        "petal width (cm)": [0.2, 0.2, 0.2],
        "target": [0, 0, 1]
    })
    x_scaled, y, scaler = transform_features(data)
    assert x_scaled.shape[0] == len(data)
    assert len(y) == len(data)
    assert hasattr(scaler, "mean_")
    