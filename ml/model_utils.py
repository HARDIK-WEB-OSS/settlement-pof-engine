"""Shared feature schema, preprocessing, scoring, explanation and drift utilities."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

SDA_CUTOFF_HOUR = 21
SDA_CUTOFF_MINUTE = 0
MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE = 9, 30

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

ML_DIR = Path(__file__).resolve().parent
SAVED_MODEL_DIR = ML_DIR / "saved_model"
PIPELINE_PATH = SAVED_MODEL_DIR / "pof_pipeline.joblib"
METADATA_PATH = SAVED_MODEL_DIR / "model_metadata.json"
REFERENCE_PROFILE_PATH = SAVED_MODEL_DIR / "reference_profile.json"

POST_SETTLEMENT_COLUMNS = ["Settled_On_Time"]


def build_preprocessor() -> ColumnTransformer:
    """The one and only place the preprocessing pipeline is defined."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model features from raw trade fields (batch CSV or API payload)."""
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
    """Map snake_case API payload fields to the internal Title_Case schema."""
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


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def apply_calibration(raw_scores: np.ndarray, calibration: dict | None) -> np.ndarray:
    """Platt-scale raw scores: p = sigmoid(a * logit(raw) + b). No-op if calibration is None."""
    raw_scores = np.asarray(raw_scores, dtype=float)
    if not calibration:
        return raw_scores
    z = calibration["a"] * _logit(raw_scores) + calibration["b"]
    return 1.0 / (1.0 + np.exp(-z))


def score_trades_raw(df: pd.DataFrame, pipeline) -> np.ndarray:
    """Uncalibrated model output. Use for SHAP / ranking only."""
    df_eng = engineer_features(df)
    return pipeline.predict_proba(df_eng[ALL_FEATURES])[:, 1]


def score_trades(df: pd.DataFrame, pipeline, metadata: dict | None = None) -> np.ndarray:
    """Calibrated probability that each trade fails."""
    if metadata is None:
        try:
            metadata = load_metadata()
        except FileNotFoundError:
            metadata = {}
    return apply_calibration(score_trades_raw(df, pipeline), metadata.get("calibration"))


DEFAULT_ALERT_THRESHOLD = 0.0698
DEFAULT_HIGH_THRESHOLD = 0.5


def risk_flag_for_score(pof_score: float, metadata: dict | None = None) -> str:
    """HIGH if PoF >= high_threshold, MEDIUM if >= alert_threshold, else LOW."""
    md = metadata or {}
    alert = md.get("alert_threshold", DEFAULT_ALERT_THRESHOLD)
    high = md.get("high_threshold", DEFAULT_HIGH_THRESHOLD)
    if pof_score >= high:
        return "HIGH"
    if pof_score >= alert:
        return "MEDIUM"
    return "LOW"


PSI_WARN, PSI_ALERT = 0.10, 0.25  # conventional PSI bands


def build_reference_profile(df_eng: pd.DataFrame, scores: np.ndarray | None = None,
                            n_bins: int = 10) -> dict:
    """Training-period distribution of each input (and optionally the score) for drift checks."""
    profile: dict = {"numeric": {}, "categorical": {}}
    numeric_cols = [c for c in NUMERIC_FEATURES if c not in ("Cross_Border", "day_of_week")]
    for col in numeric_cols:
        edges = np.unique(np.quantile(df_eng[col].astype(float), np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(df_eng[col].astype(float), bins=edges)[0]
        profile["numeric"][col] = {
            "edges": [None if not np.isfinite(e) else float(e) for e in edges],
            "proportions": (counts / counts.sum()).tolist(),
        }
    for col in CATEGORICAL_FEATURES + ["Cross_Border", "day_of_week"]:
        shares = df_eng[col].astype(str).value_counts(normalize=True)
        profile["categorical"][col] = {str(k): float(v) for k, v in shares.items()}
    if scores is not None:
        edges = np.unique(np.quantile(scores, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(scores, bins=edges)[0]
        profile["pof_score"] = {
            "edges": [None if not np.isfinite(e) else float(e) for e in edges],
            "proportions": (counts / counts.sum()).tolist(),
        }
    return profile


def _psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compute_drift(profile: dict, df_eng: pd.DataFrame, scores: np.ndarray | None = None) -> pd.DataFrame:
    """PSI of each feature in df_eng against the reference profile."""
    rows = []

    def binned(spec, values):
        edges = [(-np.inf if i == 0 else np.inf) if e is None else e for i, e in enumerate(spec["edges"])]
        counts = np.histogram(np.asarray(values, float), bins=edges)[0]
        return counts / max(counts.sum(), 1)

    for col, spec in profile.get("numeric", {}).items():
        if col in df_eng:
            rows.append((col, "numeric", _psi(spec["proportions"], binned(spec, df_eng[col]))))
    for col, shares in profile.get("categorical", {}).items():
        if col in df_eng:
            live = df_eng[col].astype(str).value_counts(normalize=True)
            cats = sorted(set(shares) | set(live.index))
            rows.append((col, "categorical",
                         _psi([shares.get(c, 0.0) for c in cats], [live.get(c, 0.0) for c in cats])))
    if scores is not None and "pof_score" in profile:
        rows.append(("pof_score (prediction)", "output",
                     _psi(profile["pof_score"]["proportions"], binned(profile["pof_score"], scores))))

    out = pd.DataFrame(rows, columns=["feature", "kind", "psi"])
    out["status"] = np.select([out["psi"] >= PSI_ALERT, out["psi"] >= PSI_WARN],
                              ["ALERT", "WARN"], default="OK")
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def explain_trade(df_row: pd.DataFrame, pipeline, top_n: int = 6) -> list[tuple[str, float]]:
    """Top SHAP contributions for one trade (XGBoost pred_contribs, else global importances)."""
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
    """Normalize shap.TreeExplainer output to an (n_samples, n_features) fail-class array."""
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = np.array(shap_values[1])
    else:
        shap_values = np.array(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    return shap_values
