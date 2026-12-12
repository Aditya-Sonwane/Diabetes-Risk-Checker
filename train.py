import json
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.model import (FEATURES, HIGH_CUT, LOW_CUT, METRICS_PATH, MODEL_PATH, TARGET, _encode,
                       build_pipeline, load_data, risk_band)

SEED = 42
GRID = {"model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 4, 6],
        "model__max_iter": [150, 300],
        "model__l2_regularization": [0.0, 1.0]}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    logit = Pipeline([("encode", FunctionTransformer(_encode)), ("scale", StandardScaler()),
                      ("model", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
    logit_auc = roc_auc_score(y_te, logit.predict_proba(X_te)[:, 1])

    gs = GridSearchCV(build_pipeline(), GRID, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
    best = gs.best_estimator_
    p = best.predict_proba(X_te)[:, 1]
    bands = np.array([risk_band(v) for v in p])
    flagged = bands != "lower"  # moderate or higher counts as "flagged for follow-up"

    test = {
        "roc_auc": roc_auc_score(y_te, p),
        "accuracy_at_0.5": accuracy_score(y_te, p >= 0.5),
        "majority_class_accuracy": 1 - y_te.mean(),
        "balanced_accuracy_flagged": balanced_accuracy_score(y_te, flagged),
        "recall_flagged": float(y_te[flagged].sum() / y_te.sum()),
        "specificity_flagged": float((~flagged & (y_te == 0)).sum() / (y_te == 0).sum()),
        "brier": brier_score_loss(y_te, p),
        "logistic_regression_auc": logit_auc,
    }
    band_table = {b: {"share_of_people": float((bands == b).mean()),
                      "actual_diabetes_rate": float(y_te[bands == b].mean())}
                  for b in ("lower", "moderate", "higher")}
    by_sex = {s: roc_auc_score(y_te[X_te.sex == s], p[(X_te.sex == s).values])
              for s in ("female", "male")}
    print("best params:", gs.best_params_, "CV AUC:", round(gs.best_score_, 4))
    print({k: round(v, 4) for k, v in test.items()})
    print(band_table, by_sex)

    final = build_pipeline(**{k.split("__")[1]: v for k, v in gs.best_params_.items()}).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)

    prevalence = df.groupby(["sex", "age_group"])[TARGET].mean().round(4)
    METRICS_PATH.write_text(json.dumps({
        "best_params": gs.best_params_, "cv_auc": gs.best_score_, "test": test,
        "bands": band_table, "auc_by_sex": by_sex, "rows": len(df),
        "train_rows": len(X_tr), "test_rows": len(X_te),
        "overall_rate": float(y.mean()),
        "prevalence": {f"{s}|{a}": v for (s, a), v in prevalence.items()},
        "thresholds": {"low": LOW_CUT, "high": HIGH_CUT},
    }, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
