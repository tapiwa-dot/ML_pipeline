import numpy as np
from src.monitoring.drift_detection import detect_drift

def test_detect_drift_return_bool():
    x_ref = np.random.normal(0, 1,(100, 4))
    x_new = np.random.normal(0.1, 1, (100, 4))
    drift_detected = detect_drift(x_ref, x_new)
    assert isinstance(drift_detected, bool)