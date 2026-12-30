"""Baseline Logistic Regression xG model."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_NUM = ["distance", "angle", "under_pressure", "first_time"]
FEATURE_CAT = ["body_part", "shot_type"]
FEATURES = FEATURE_NUM + FEATURE_CAT


def build_xg_pipeline(random_state: int = 42) -> Pipeline:
    """Create a scikit-learn preprocessing + Logistic Regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_CAT),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def _prepare_features(shots_df: pd.DataFrame) -> pd.DataFrame:
    df = shots_df[FEATURES].copy()
    for col in ("under_pressure", "first_time"):
        df[col] = df[col].astype(int)
    return df


def train_xg_model(
    shots_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train a baseline xG model and return (fitted_pipeline, metrics_dict)."""
    if len(shots_df) < 10:
        raise ValueError("Need at least 10 shot rows to train and evaluate an xG model.")
    y = shots_df["is_goal"].astype(int)
    if y.nunique() < 2:
        raise ValueError("Need both goal and non-goal examples to train an xG model.")

    x = _prepare_features(shots_df)
    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    model = build_xg_pipeline(random_state=random_state)
    model.fit(x_train, y_train)
    probs = model.predict_proba(x_test)[:, 1]

    roc_auc = float(roc_auc_score(y_test, probs)) if y_test.nunique() == 2 else None
    metrics: dict[str, Any] = {
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "log_loss": round(float(log_loss(y_test, probs, labels=[0, 1])), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
    }
    return model, metrics


def predict_xg(model: Pipeline, shots_df: pd.DataFrame) -> pd.Series:
    """Predict goal probabilities in [0, 1] for each shot row."""
    if shots_df.empty:
        return pd.Series([], dtype=float, index=shots_df.index)
    x = _prepare_features(shots_df)
    probs = model.predict_proba(x)[:, 1]
    return pd.Series(probs, index=shots_df.index, name="pred_xg")


def save_model(model: Pipeline, path: Path | str) -> Path:
    """Save a fitted xG pipeline atomically with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(model, tmp_path)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def load_model(path: Path | str) -> Pipeline:
    """Load a previously saved xG pipeline."""
    return joblib.load(Path(path))
