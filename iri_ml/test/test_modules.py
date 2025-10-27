import numpy as np
import os
from src.models.model_manager import train_model, evaluate_model, load_model

def test_train_and_load_model(tmp_path):
    x = np.random.rand(10, 4)
    y = np.random.rand(10, 3)
    model = train_model()
    assert hasattr(model, "predict")
    
    #verify model file saved 
    assert os.path.exists("models/iris_predict.pkl")
    
    # Reload model and set
    loaded_model = load_model()
    preds = loaded_model.predict(x)
    assert len(preds) == len(y)
    
def test_evaluate_model_returns_accuracy():
    x = np.random.rand(10, 4)
    y = np.random.rand(10, 3)
    model = train_model(x, y)
    acc = evaluate_model(model, x, y)
    assert 0 <= acc <= 1