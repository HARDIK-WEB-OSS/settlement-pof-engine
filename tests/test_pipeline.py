"""
Pytest suite. Tests that need the trained model or holdout set skip if absent.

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
    ALL_FEATURES, METADATA_PATH, PIPELINE_PATH, POST_SETTLEMENT_COLUMNS, PSI_ALERT,
    PSI_WARN, REFERENCE_PROFILE_PATH, build_reference_profile, compute_drift,
    engineer_features, explain_trade, load_metadata, load_pipeline,
    risk_flag_for_score, score_trades,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_PATH = PROJECT_ROOT / "data" / "holdout_test_set.csv"

EXPECTED_RAW_COLUMNS = {
    "Trade_ID", "Counterparty_LEI", "Asset_Class", "Cross_Border",
    "Execution_Timestamp", "SSI_Status", "Trade_Value_USD",
    "Settlement_Location", "Historical_Fail_Rate_30D", "minutes_to_cutoff",
    "Settled_On_Time",
}

MIN_ACCEPTABLE_RECALL = 0.45


@pytest.fixture(scope="module")
def small_synthetic_df():
    rng = np.random.default_rng(123)
    return generate_synthetic_trades(3000, rng=rng)


def _requires_trained_model():
    if not PIPELINE_PATH.exists():
        pytest.skip("Trained model not found -- run `python ml/train_model.py` first.")


def test_synthetic_schema(small_synthetic_df):
    assert EXPECTED_RAW_COLUMNS.issubset(set(small_synthetic_df.columns))


def test_synthetic_no_nulls(small_synthetic_df):
    assert small_synthetic_df.isnull().sum().sum() == 0


def test_synthetic_fail_rate_in_plausible_range(small_synthetic_df):
    fail_rate = 1 - small_synthetic_df["Settled_On_Time"].mean()
    assert 0.01 <= fail_rate <= 0.15


def test_engineer_features_adds_expected_columns(small_synthetic_df):
    engineered = engineer_features(small_synthetic_df.drop(columns=["minutes_to_cutoff"]))
    assert "minutes_to_cutoff" in engineered.columns
    assert "day_of_week" in engineered.columns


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


def test_no_post_settlement_columns_are_features():
    assert not set(POST_SETTLEMENT_COLUMNS) & set(ALL_FEATURES)
    assert "Trade_ID" not in ALL_FEATURES and "Counterparty_LEI" not in ALL_FEATURES


def _requires_metadata_v2():
    _requires_trained_model()
    md = load_metadata()
    if "split" not in md:
        pytest.skip("Model trained before time-based evaluation -- re-run ml/train_model.py.")
    return md


def test_split_is_time_based_and_ordered():
    md = _requires_metadata_v2()
    sp = md["split"]
    assert sp["method"].startswith("time_based")
    assert pd.Timestamp(sp["train"]["end"]) < pd.Timestamp(sp["validation"]["start"])
    assert pd.Timestamp(sp["validation"]["end"]) < pd.Timestamp(sp["test"]["start"])


def test_holdout_is_the_latest_period():
    md = _requires_metadata_v2()
    if not HOLDOUT_PATH.exists():
        pytest.skip("Holdout set not found.")
    holdout = pd.read_csv(HOLDOUT_PATH, parse_dates=["Execution_Timestamp"])
    assert holdout["Execution_Timestamp"].min() >= pd.Timestamp(md["split"]["test"]["start"])


def test_alert_threshold_matches_stated_costs():
    md = _requires_metadata_v2()
    c = md["costs"]
    expected = c["false_alert_usd"] / (c["false_alert_usd"] + c["missed_fail_usd"])
    assert md["alert_threshold"] == pytest.approx(expected)


def test_scores_are_calibrated_on_holdout():
    md = _requires_metadata_v2()
    if not HOLDOUT_PATH.exists():
        pytest.skip("Holdout set not found.")
    holdout = pd.read_csv(HOLDOUT_PATH, parse_dates=["Execution_Timestamp"])
    y = (1 - holdout["Settled_On_Time"]).to_numpy()
    p = score_trades(holdout, load_pipeline(), md)
    assert abs(p.mean() - y.mean()) < 0.01
    brier = np.mean((p - y) ** 2)
    assert brier < np.mean((y.mean() - y) ** 2)  # beats a constant base-rate forecast


def test_triage_reduction_is_reproducible():
    md = _requires_metadata_v2()
    if not HOLDOUT_PATH.exists():
        pytest.skip("Holdout set not found.")
    holdout = pd.read_csv(HOLDOUT_PATH, parse_dates=["Execution_Timestamp"])
    p = score_trades(holdout, load_pipeline(), md)
    flagged = int((p >= md["alert_threshold"]).sum())
    assert flagged == md["triage"]["flagged"]
    assert 1 - flagged / len(holdout) == pytest.approx(md["triage"]["triage_reduction"])


def test_risk_flags_follow_metadata_tiers():
    md = {"alert_threshold": 0.07, "high_threshold": 0.5}
    assert risk_flag_for_score(0.01, md) == "LOW"
    assert risk_flag_for_score(0.07, md) == "MEDIUM"
    assert risk_flag_for_score(0.5, md) == "HIGH"


def test_psi_quiet_on_same_distribution_and_fires_on_shift():
    full = engineer_features(generate_synthetic_trades(25000, rng=np.random.default_rng(1)))
    ref, same = full.iloc[:20000], full.iloc[20000:].copy()
    profile = build_reference_profile(ref)
    quiet = compute_drift(profile, same)
    assert (quiet["psi"] < PSI_WARN).all(), quiet

    shifted = same.copy()
    shifted["Trade_Value_USD"] *= 5
    loud = compute_drift(profile, shifted).set_index("feature")
    assert loud.loc["Trade_Value_USD", "psi"] >= PSI_ALERT


def test_reference_profile_saved():
    _requires_metadata_v2()
    assert REFERENCE_PROFILE_PATH.exists()


def test_psi_detects_new_counterparty_population():
    """Separate generator calls draw new counterparty risk levels; PSI should flag it."""
    ref = engineer_features(generate_synthetic_trades(20000, rng=np.random.default_rng(1)))
    other = engineer_features(generate_synthetic_trades(20000, rng=np.random.default_rng(2)))
    drift = compute_drift(build_reference_profile(ref), other).set_index("feature")
    assert drift.loc["Historical_Fail_Rate_30D", "psi"] >= PSI_WARN
