"""
Compare the app's XGBoost model with simpler options on the demo set, using
5-fold stratified cross-validation so no score comes from data a model trained on.

    python evaluate.py
"""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)  # streamlit complains when imported outside `streamlit run`

sys.path.insert(0, str(Path(__file__).resolve().parent))
import likely_seller_demo as app  # noqa: E402


def xgboost():
    return app.XGBClassifier(n_estimators=220, learning_rate=0.08, max_depth=4, min_child_weight=1.5,
                             subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def main(path="demo_properties.csv"):
    data = app.add_training_labels(app.engineer_features(pd.read_csv(path)))
    X, y = data[app.FEATURE_COLUMNS].astype(float), data[app.LABEL_COLUMN]
    scores: dict = {"XGBoost (the app's model)": [], "Logistic regression": [],
                    "Rule of thumb": [], "Years since last sale only": []}
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        for name, make in (("XGBoost (the app's model)", xgboost), ("Logistic regression", logistic)):
            model = make().fit(X.iloc[train], y.iloc[train])
            scores[name].append(roc_auc_score(y.iloc[test], model.predict_proba(X.iloc[test])[:, 1]))
        scores["Rule of thumb"].append(roc_auc_score(y.iloc[test], app.rule_of_thumb(X.iloc[test])))
        scores["Years since last sale only"].append(roc_auc_score(y.iloc[test], X.iloc[test]["years_since_last_sale"]))

    print(f"{len(y)} properties, {y.mean():.0%} sold next year, 5-fold stratified CV\n")
    print("| Method | AUC (mean ± sd) |\n|---|---|")
    for name, values in scores.items():
        print(f"| {name} | {np.mean(values):.3f} ± {np.std(values):.3f} |")


if __name__ == "__main__":
    main()
