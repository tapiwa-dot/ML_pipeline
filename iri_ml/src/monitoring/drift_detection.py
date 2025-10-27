import numpy as np
from alibi_detect.cd import KSDrift

def detect_drift(x_ref, x_new):
    cd = KSDrift(x_ref, p_val=0.05)
    preds = cd.predict(x_new)
    return preds['data']['is_drift']