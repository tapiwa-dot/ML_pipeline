import numpy as np
from src.models.model_manager import load_model

def run_inference(sample: np.ndarray):
    model = load_model()
    pred = model.predict(sample)
    return pred
    