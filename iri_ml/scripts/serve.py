from fastapi import FastAPI
import numpy as np
from pipelines.inference import run_inference  


app = FastAPI(title= "Iris Model API")

@app.post("/predict/")
def predict(features: list):
    sample = np.array(features).reshape(1, -1)
    pred = run_inference(sample)
    return {"prediction": int(pred[0])}