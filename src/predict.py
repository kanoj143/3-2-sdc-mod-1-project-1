import joblib
import pandas as pd
from typing import List, Dict, Any
from .config import BEST_MODEL_PATH

def load_trained_model(path: str = BEST_MODEL_PATH):
    return joblib.load(path)

def predict_from_dicts(records: List[Dict[str, Any]], model_path: str = BEST_MODEL_PATH):
    model = load_trained_model(model_path)
    df = pd.DataFrame(records)
    preds = model.predict(df)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(df)[:, 1]
    else:
        probs = None
    return preds, probs
