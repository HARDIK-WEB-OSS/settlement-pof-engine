"""
Shared feature schema, preprocessing, model loading, scoring, and
explanation utilities for the Settlement PoF Engine.

This module is the single source of truth for:
  - which raw columns the model consumes,
  - how those raw columns are engineered into model-ready features,
  - how the trained pipeline is loaded and used to score / explain trades.

Centralizing this here -- instead of re-implementing pieces of it in
api/main.py, dashboard/app.py, and streaming/trade_simulator.py -- is a
deliberate design choice: it's what prevents training and serving from
silently drifting apart, a common source of real-world "train/serve skew"
bugs in production ML systems.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Settlement-cycle constants
# ---------------------------------------------------------------------------
# Same-Day Affirmation (SDA) cutoff used throughout the US T+1 playbook:
# DTCC's cutoff for affirming institutional trades is 9:00 PM ET on trade
# date. Trades executed later in the day carry less same-day buffer to
# resolve SSI/matching exceptions before that cutoff, which is exactly the
# "time pressure" signal minutes_to_cutoff is meant to capture.
SDA_CUTOFF_HOUR = 21
SDA_CUTOFF_MINUTE = 0
MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE = 9, 30

# ---------------------------------------------------------------------------
# Feature schema (single source of truth)
# ---------------------------------------------------------------------------
# NOTE: Counterparty_LEI is intentionally *excluded* from model features.
# With ~150 counterparties, one-hot-encoding the raw LEI would let the model
# partly memorize per-counterparty base rates through a high-cardinality ID
# rather than learning from behavior -- and it would be useless for any
# counterparty the model hasn't seen before (a real cold-start problem).
# Historical_Fail_Rate_30D already carries the counterparty's risk signal
# in a form that generalizes to counterparties outside the training set.
CATEGORICAL_FEATURES = ["Asset_Class", "SSI_Status", "Settlement_Location"]
NUMERIC_FEATURES = [
    "Cross_Border",
    "Trade_Value_USD",
    "Historical_Fail_Rate_30D",
    "minutes_to_cutoff",
    "day_of_week",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

RAW_REQUIRED_COLUMNS = [
    "Asset_Class", "Cross_Border", "Execution_Timestamp", "SSI_Status",
    "Trade_Value_USD", "Settlement_Location", "Historical_Fail_Rate_30D",
]

# ---------------------------------------------------------------------------
# Artifact paths
# ---------------------------------------------------------------------------
ML_DIR = Path(__file__).resolve().parent
SAVED_MODEL_DIR = ML_DIR / "saved_model"
PIPELINE_PATH = SAVED_MODEL_DIR / "pof_pipeline.joblib"
METADATA_PATH = SAVED_MODEL_DIR / "model_metadata.json"


def build_preprocessor() -> ColumnTransformer:
    """The one and only place the preprocessing pipeline is defined."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model-ready columns from raw trade fields.

    Safe to call on both the batch training CSV (which already carries
    minutes_to_cutoff from data generation) and a single incoming API
    payload (which only has Execution_Timestamp) -- this function is the
    only place that knows how to bridge the two.
    """
    df = df.copy()
    df["Cross_Border"] = df["Cross_Border"].astype(int)

    ts = pd.to_datetime(df["Execution_Timestamp"])
    df["day_of_week"] = ts.dt.dayofweek

    if "minutes_to_cutoff" not in df.columns:
        minutes_after_open = (ts.dt.hour - MARKET_OPEN_HOUR) * 60 + (ts.dt.minute - MARKET_OPEN_MINUTE)
        cutoff_minutes_from_open = (
            SDA_CUTOFF_HOUR * 60 + SDA_CUTOFF_MINUTE - (MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE)
        )
        df["minutes_to_cutoff"] = cutoff_minutes_from_open - minutes_after_open

    return df


def payload_records_to_dataframe(records: list[dict]) -> pd.DataFrame:
    """Map the API's snake_case payload fields to the internal Title_Case
    feature schema (mirrors how a real trade-capture system's field names
    often differ from a clean external API contract)."""
    rename_map = {
        "trade_id": "Trade_ID",
        "counterparty_lei": "Counterparty_LEI",
        "asset_class": "Asset_Class",
        "cross_border": "Cross_Border",
        "execution_timestamp": "Execution_Timestamp",
        "ssi_status": "SSI_Status",
        "trade_value_usd": "Trade_Value_USD",
        "settlement_location": "Settlement_Location",
        "historical_fail_rate_30d": "Historical_Fail_Rate_30D",
    }
    return pd.DataFrame(records).rename(columns=rename_map)


def load_pipeline():
    """Load the serialized preprocessing+model pipeline."""
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {PIPELINE_PATH}. Run `python ml/train_model.py` first."
        )
    return joblib.load(PIPELINE_PATH)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"No model metadata found at {METADATA_PATH}. Run `python ml/train_model.py` first."
        )
    with open(METADATA_PATH) as f:
        return json.load(f)


def score_trades(df: pd.DataFrame, pipeline) -> np.ndarray:
    """Return PoF scores (probability of Settled_On_Time == 0) for each row."""
    df_eng = engineer_features(df)
    return pipeline.predict_proba(df_eng[ALL_FEATURES])[:, 1]


def risk_flag_for_score(pof_score: float) -> str:
    if pof_score > 0.85:
        return "HIGH"
    elif pof_score > 0.5:
        return "MEDIUM"
    return "LOW"


def explain_trade(df_row: pd.DataFrame, pipeline, top_n: int = 6) -> list[tuple[str, float]]:
    """Top contributing features for a single trade's PoF score.

    Uses XGBoost's native `pred_contribs` (exact TreeSHAP values computed
    inside libxgboost) when the final model is XGBoost -- fast enough for
    real-time use without pulling the full `shap` package into the serving
    path. Falls back to global feature importances for non-XGBoost models
    (e.g. if the Random Forest baseline were ever the deployed model).
    """
    df_eng = engineer_features(df_row)
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    X = preprocessor.transform(df_eng[ALL_FEATURES])
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(clf, "get_booster"):
        import xgboost as xgb
        dmatrix = xgb.DMatrix(X, feature_names=feature_names)
        contribs = clf.get_booster().predict(dmatrix, pred_contribs=True)[0]
        pairs = list(zip(feature_names, contribs[:-1]))  # last column is the bias term
    else:
        pairs = list(zip(feature_names, clf.feature_importances_))

    pairs.sort(key=lambda p: abs(p[1]), reverse=True)
    return pairs[:top_n]


def shap_values_for_positive_class(explainer, X) -> np.ndarray:
    """Normalize the several shapes shap.TreeExplainer can return across
    model types/versions down to a single (n_samples, n_features) array of
    SHAP values for the positive (fail) class."""
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = np.array(shap_values[1])
    else:
        shap_values = np.array(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    return shap_values
