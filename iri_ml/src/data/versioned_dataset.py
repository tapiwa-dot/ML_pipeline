import pandas as pd
from sklearn.datasets import load_iris
from pathlib import Path

def load_data(version: str = "v1") -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    data=iris.frame 
    data["target"] = iris.target 
    save_path = Path(f"data/{version}")
    save_path.mkdir(parents=True, exist_ok=True)
    data.to_csv(save_path / "iris.csv", index=False)
    return data