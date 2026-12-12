from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetes_survey.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

FEATURES = ["age_group", "sex", "bmi", "high_bp", "high_chol", "smoker",
            "physically_active", "heart_disease", "stroke", "general_health",
            "difficulty_walking"]
TARGET = "diabetes"

# Risk bands on the model's estimated probability (about 14% of adults in the data have diabetes).
LOW_CUT, HIGH_CUT = 0.10, 0.25


def age_to_group(age):
    """Survey age bands: 1 = 18-24, 2 = 25-29, ... 12 = 75-79, 13 = 80+."""
    if age < 25:
        return 1
    return int(min(13, (age - 25) // 5 + 2))


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def _encode(X):
    X = X.copy()
    X["sex"] = (X["sex"] == "male").astype(int)
    return X[FEATURES]


def build_pipeline(**params):
    params = {"random_state": 42, **params}
    return Pipeline([("encode", FunctionTransformer(_encode)),
                     ("model", HistGradientBoostingClassifier(**params))])


def risk_band(p):
    return "lower" if p < LOW_CUT else "higher" if p >= HIGH_CUT else "moderate"


def predict_risk(model, person):
    return float(model.predict_proba(pd.DataFrame([person]))[0, 1])
