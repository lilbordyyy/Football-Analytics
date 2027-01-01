"""xG models (Logistic Regression baseline & HistGradientBoosting) with freeze-frame features."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

FREEZE_FRAME_FEATURES = [
    "defenders_in_triangle",
    "gk_dist_to_goal",
    "gk_angle_offset",
    "closest_defender_dist",
]
FEATURE_NUM = ["distance", "angle", "under_pressure", "first_time", *FREEZE_FRAME_FEATURES]
FEATURE_CAT = ["body_part", "shot_type"]
FEATURES = FEATURE_NUM + FEATURE_CAT
MODEL_TYPES = ("logreg", "hgb")


def build_xg_pipeline(random_state: int = 42, model_type: str = "logreg") -> Pipeline:
    """Create a scikit-learn preprocessing + classifier pipeline ('logreg' or 'hgb')."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Choose from {MODEL_TYPES}.")

    if model_type == "logreg":
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_pipe, FEATURE_NUM),
                ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_CAT),
            ]
        )
        clf = LogisticRegression(max_iter=1000, random_state=random_state)
    else:
        num_pipe = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_pipe, FEATURE_NUM),
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                    ),
                    FEATURE_CAT,
                ),
            ]
        )
        clf = HistGradientBoostingClassifier(random_state=random_state, min_samples_leaf=5)

    return Pipeline(steps=[("prep", preprocessor), ("clf", clf)])


def _prepare_features(shots_df: pd.DataFrame) -> pd.DataFrame:
    df = shots_df.copy()
    for col in FREEZE_FRAME_FEATURES:
        if col not in df.columns:
            df[col] = math.nan
    df = df[FEATURES].copy()
    for col in ("under_pressure", "first_time"):
        df[col] = df[col].isin([True, 1]).astype(int)
    for col in ("distance", "angle", *FREEZE_FRAME_FEATURES):
        vals = pd.to_numeric(df[col], errors="coerce")
        df[col] = vals.where(np.isfinite(vals), np.nan)
    for col in FEATURE_CAT:
        df[col] = df[col].fillna("Unknown").astype(str)
    return df


def _filter_regular_shots(shots_df: pd.DataFrame) -> pd.DataFrame:
    filtered = shots_df
    if "period" in filtered.columns:
        filtered = filtered.loc[~filtered["period"].eq(5).fillna(False)]
    if "is_shootout" in filtered.columns:
        filtered = filtered.loc[~filtered["is_shootout"].eq(True).fillna(False)]
    return filtered


def split_xg_dataset(
    shots_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    include_shootout: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split shot rows into (train_df, test_df), guaranteeing both classes in train."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")
    if not include_shootout:
        shots_df = _filter_regular_shots(shots_df)
    if len(shots_df) < 10:
        raise ValueError("Need at least 10 shot rows to train and evaluate an xG model.")
    y = shots_df["is_goal"].astype(int)
    if y.nunique() < 2:
        raise ValueError("Need both goal and non-goal examples to train an xG model.")

    n_samples = len(shots_df)
    n_test = math.ceil(n_samples * test_size)
    n_train = n_samples - n_test
    if n_train < 2 or n_test < 1:
        raise ValueError("test_size leaves too few rows for train/test evaluation.")

    positions = np.arange(n_samples)
    min_class_count = int(y.value_counts().min())
    stratify = y if (min_class_count >= 2 and n_test >= 2 and n_train >= 2) else None
    train_pos, test_pos = train_test_split(
        positions,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    y_values = y.to_numpy()
    if len(np.unique(y_values[train_pos])) < 2:
        present_class = int(y_values[train_pos[0]])
        missing_mask = y_values[test_pos] != present_class
        swap_test_idx = int(np.flatnonzero(missing_mask)[0])
        train_pos = train_pos.copy()
        test_pos = test_pos.copy()
        train_pos[0], test_pos[swap_test_idx] = test_pos[swap_test_idx], train_pos[0]

    return shots_df.iloc[train_pos], shots_df.iloc[test_pos]


def train_xg_model(
    shots_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    model_type: str = "logreg",
    include_shootout: bool = False,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train an xG model ('logreg' or 'hgb') and return (fitted_pipeline, metrics_dict)."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Choose from {MODEL_TYPES}.")

    train_df, test_df = split_xg_dataset(
        shots_df,
        test_size=test_size,
        random_state=random_state,
        include_shootout=include_shootout,
    )
    model, metrics, _ = _fit_and_score(train_df, test_df, model_type, random_state)
    return model, metrics


def benchmark_xg(shots_df: pd.DataFrame, random_state: int = 42) -> list[dict[str, Any]]:
    """Evaluate both pipelines on the same held-out quarter of whole matches."""
    shots = _filter_regular_shots(shots_df)
    match_ids = sorted(shots["match_id"].unique())
    if len(match_ids) < 2:
        raise ValueError("Need at least two matches with non-shootout shots to benchmark xG.")

    _, test_ids = train_test_split(match_ids, test_size=0.25, random_state=random_state)
    held_out = shots["match_id"].isin(test_ids)
    train_df, test_df = shots.loc[~held_out], shots.loc[held_out]
    if train_df["is_goal"].nunique() < 2:
        raise ValueError("Training matches must contain both goals and non-goals.")

    results = []
    for model_type in MODEL_TYPES:
        _, metrics, probs = _fit_and_score(train_df, test_df, model_type, random_state)
        rates, means = calibration_curve(
            test_df["is_goal"], probs, n_bins=10, strategy="uniform", pos_label=1
        )
        metrics["calibration"] = list(zip(means, rates, strict=True))
        results.append(metrics)
    return results


def _fit_and_score(
    train_df: pd.DataFrame, test_df: pd.DataFrame, model_type: str, random_state: int
) -> tuple[Pipeline, dict[str, Any], np.ndarray]:
    x_train = _prepare_features(train_df)
    y_train = train_df["is_goal"].astype(int)
    x_test = _prepare_features(test_df)
    y_test = test_df["is_goal"].astype(int)

    model = build_xg_pipeline(random_state=random_state, model_type=model_type)
    model.fit(x_train, y_train)
    probs = model.predict_proba(x_test)[:, 1]

    roc_auc = float(roc_auc_score(y_test, probs)) if y_test.nunique() == 2 else None
    metrics: dict[str, Any] = {
        "model_type": model_type,
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "log_loss": round(float(log_loss(y_test, probs, labels=[0, 1])), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
    }
    return model, metrics, probs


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
    """Load a previously saved xG pipeline.

    Only load trusted local `.joblib` files; joblib deserialization can execute code.
    """
    return joblib.load(Path(path))
