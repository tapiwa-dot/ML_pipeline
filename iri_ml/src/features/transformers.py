import pandas as pd
from sklearn.preprocessing import StandardScaler

def transform_features(data: pd.DataFrame):
    x = data.drop(columns=["target"])
    scaler = StandardScaler()
    x_scaler = scaler.fit_transform(x)
    return x_scaler, data["target"], scaler