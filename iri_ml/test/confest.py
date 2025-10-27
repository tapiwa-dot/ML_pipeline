import pytest 
import os
from pathlib import Path
import shutil

@pytest.fixture(autouse=True)
def clean_environment(tmp_path):
    for folder in ["data", "models"]:
        path = Path(folder)
        if path.exists():
            shutil.rmtree(path)
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    yield
    