# src/supervised_models.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42


def build_feature_pipeline(numeric_cols, categorical_cols, model):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("model", model)])


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str,
    use_phenotype: bool,
    cfg: TrainConfig | None = None,
) -> Dict[str, Any]:
    if cfg is None:
        cfg = TrainConfig()

    df_local = df.copy()

    # Features for supervised learning (expand later if you want)
    base_numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    base_categorical = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    # Keep only columns that exist (dataset variants differ)
    base_numeric = [c for c in base_numeric if c in df_local.columns]
    base_categorical = [c for c in base_categorical if c in df_local.columns]

    # Ensure target is integer
    df_local[target_col] = df_local[target_col].astype(int)

    categorical_cols = list(base_categorical)

    if use_phenotype:
        if "phenotype_id" not in df_local.columns:
            raise KeyError("phenotype_id not found. Build phenotype dataset first.")
        # Treat phenotype as categorical explicitly
        df_local["phenotype_id"] = df_local["phenotype_id"].astype(str)
        categorical_cols.append("phenotype_id")

    numeric_cols = list(base_numeric)

    X = df_local[numeric_cols + categorical_cols].copy()
    y = df_local[target_col].copy()

    # Safe stratify (avoids crash if any class has too few samples)
    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=stratify,
    )

    models = {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(n_estimators=300, random_state=cfg.random_state),
    }

    results: Dict[str, Any] = {}

    for name, model in models.items():
        pipe = build_feature_pipeline(numeric_cols, categorical_cols, model)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        auc = None
        if y.nunique() == 2 and hasattr(pipe, "predict_proba"):
            y_prob = pipe.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)

        results[name] = {
            "accuracy": acc,
            "roc_auc": auc,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, digits=4),
        }

    return results
