"""
Pytest suite for the Settlement PoF Engine.

Some tests need the trained model artifact (ml/saved_model/) and/or the
holdout set (data/holdout_test_set.csv), both produced by
`python ml/train_model.py`. Those tests skip with a clear message if the
prerequisite hasn't been run yet, so `pytest` stays runnable at any stage
of the pipeline rather than failing outright.

Run: pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.generate_synthetic_data import generate_synthetic_trades  # noqa: E402
from ml.model_utils import (  # noqa: E402
    METADATA_PATH, PIPELINE_PATH, engineer_features, explain_trade,
    load_metadata, load_pipeline, score_trades,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_PATH = PROJECT_ROOT / "data" / "holdout_test_set.csv"

EXPECTED_RAW_COLUMNS = {
    "Trade_ID", "Counterparty_LEI", "Asset_Class", "Cross_Border",
    "Execution_Timestamp", "SSI_Status", "Trade_Value_USD",
    "Settlement_Location", "Historical_Fail_Rate_30D", "minutes_to_cutoff",
    "Settled_On_Time",
}

MIN_ACCEPTABLE_RECALL = 0.45  # safety floor, comfortably below what training achieves (~0.57)


@pytest.fixture(scope="module")
def small_synthetic_df():
    rng = np.random.default_rng(123)
    return generate_synthetic_trades(3000, rng=rng)


def _requires_trained_model():
    if not PIPELINE_PATH.exists():
        pytest.skip("Trained model not found -- run `python ml/train_model.py` first.")


# ---------------------------------------------------------------------------
# Data generation / schema
# ---------------------------------------------------------------------------

def test_synthetic_schema(small_synthetic_df):
    assert EXPECTED_RAW_COLUMNS.issubset(set(small_synthetic_df.columns))


def test_synthetic_no_nulls(small_synthetic_df):
    assert small_synthetic_df.isnull().sum().sum() == 0


def test_synthetic_fail_rate_in_plausible_range(small_synthetic_df):
    fail_rate = 1 - small_synthetic_df["Settled_On_Time"].mean()
    # Loose bound: a 3k-row sample has more variance than the full 200k run,
    # which targets a tighter 3-6% band (see data/generate_synthetic_data.py).
    assert 0.01 <= fail_rate <= 0.15


def test_engineer_features_adds_expected_columns(small_synthetic_df):
    engineered = engineer_features(small_synthetic_df.drop(columns=["minutes_to_cutoff"]))
    assert "minutes_to_cutoff" in engineered.columns
    assert "day_of_week" in engineered.columns


# ---------------------------------------------------------------------------
# Trained model artifacts
# ---------------------------------------------------------------------------

def test_model_metadata_present():
    if not METADATA_PATH.exists():
        pytest.skip("Model metadata not found -- run `python ml/train_model.py` first.")
    metadata = load_metadata()
    assert "selected_model" in metadata
    assert "decision_threshold" in metadata
    assert 0 <= metadata["metrics"]["recall"] <= 1


def test_pof_scores_valid_range(small_synthetic_df):
    _requires_trained_model()
    pipeline = load_pipeline()
    scores = score_trades(small_synthetic_df.head(200), pipeline)
    assert np.all((scores >= 0) & (scores <= 1))


def test_explain_trade_returns_top_n_features():
    _requires_trained_model()
    rng = np.random.default_rng(7)
    sample = generate_synthetic_trades(1, rng=rng)
    pipeline = load_pipeline()
    contributions = explain_trade(sample, pipeline, top_n=5)
    assert len(contributions) == 5
    assert all(isinstance(name, str) for name, _ in contributions)
    assert all(isinstance(val, (int, float, np.floating)) for _, val in contributions)


def test_recall_above_minimum_on_fixed_holdout():
    _requires_trained_model()
    if not HOLDOUT_PATH.exists():
        pytest.skip("Holdout set not found -- run `python ml/train_model.py` first.")
    pipeline = load_pipeline()
    metadata = load_metadata()
    holdout = pd.read_csv(HOLDOUT_PATH, parse_dates=["Execution_Timestamp"])
    y_true = 1 - holdout["Settled_On_Time"]
    scores = score_trades(holdout, pipeline)
    preds = (scores >= metadata["decision_threshold"]).astype(int)
    recall = recall_score(y_true, preds)
    assert recall >= MIN_ACCEPTABLE_RECALL, (
        f"Recall {recall:.3f} on fixed holdout dropped below the {MIN_ACCEPTABLE_RECALL} floor "
        f"(metadata reports {metadata['metrics']['recall']:.3f} from training time)."
    )


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def test_api_health_and_score():
    _requires_trained_model()
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        payload = {
            "trade_id": "TEST-0001",
            "counterparty_lei": "5299TESTLEI0000001XX",
            "asset_class": "Equity",
            "cross_border": False,
            "execution_timestamp": "2026-03-02T10:15:00",
            "ssi_status": "Missing",
            "trade_value_usd": 500000.0,
            "settlement_location": "DTCC",
            "historical_fail_rate_30d": 0.2,
        }
        resp = client.post("/score_trade", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["trade_id"] == "TEST-0001"
        assert 0 <= body["pof_score"] <= 1
        assert body["risk_flag"] in ("HIGH", "MEDIUM", "LOW")


def test_api_rejects_invalid_asset_class():
    _requires_trained_model()
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        payload = {
            "trade_id": "TEST-BAD",
            "counterparty_lei": "5299TESTLEI0000001XX",
            "asset_class": "Crypto",  # not a valid Literal option
            "cross_border": False,
            "execution_timestamp": "2026-03-02T10:15:00",
            "ssi_status": "Verified",
            "trade_value_usd": 500000.0,
            "settlement_location": "DTCC",
            "historical_fail_rate_30d": 0.02,
        }
        resp = client.post("/score_trade", json=payload)
        assert resp.status_code == 422
