"""
Train, compare, calibrate and serialize the PoF model.

Time-based split by trading day: train 70%, validation 10%, test 20%.
Model selection, calibration and threshold use validation only; test is scored once.

Run: python ml/train_model.py [--cost-missed-fail 1000] [--cost-false-alert 75]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model_utils import (  # noqa: E402
    ALL_FEATURES, METADATA_PATH, PIPELINE_PATH, POST_SETTLEMENT_COLUMNS,
    REFERENCE_PROFILE_PATH, SAVED_MODEL_DIR, _logit, apply_calibration,
    build_preprocessor, build_reference_profile, compute_drift,
    engineer_features, shap_values_for_positive_class,
)

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "trades_dataset.csv"
HOLDOUT_PATH = PROJECT_ROOT / "data" / "holdout_test_set.csv"
FEATURE_IMPORTANCE_PLOT = SAVED_MODEL_DIR / "feature_importance.png"
SHAP_BEESWARM_PLOT = SAVED_MODEL_DIR / "shap_beeswarm.png"
THRESHOLD_CURVE_PLOT = SAVED_MODEL_DIR / "recall_threshold_curve.png"
RELIABILITY_PLOT = SAVED_MODEL_DIR / "reliability_plot.png"
COST_CURVE_PLOT = SAVED_MODEL_DIR / "cost_curve.png"

TRAIN_FRAC, VAL_FRAC = 0.70, 0.10  # remaining 0.20 of trading days = test

DEFAULT_COST_MISSED_FAIL = 1000.0
DEFAULT_COST_FALSE_ALERT = 75.0
HIGH_TIER_THRESHOLD = 0.5  # "more likely than not to fail"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run data/generate_synthetic_data.py first.")
    return pd.read_csv(DATA_PATH, parse_dates=["Execution_Timestamp"])


def time_based_split(df: pd.DataFrame):
    """Split by whole trading day so no day spans two sets."""
    df = df.sort_values("Execution_Timestamp").reset_index(drop=True)
    days = np.sort(df["Execution_Timestamp"].dt.normalize().unique())
    n_train = int(round(len(days) * TRAIN_FRAC))
    n_val = int(round(len(days) * VAL_FRAC))
    train_days, val_days = days[:n_train], days[n_train:n_train + n_val]
    day = df["Execution_Timestamp"].dt.normalize()
    train = df[day.isin(train_days)]
    val = df[day.isin(val_days)]
    test = df[day > val_days.max()]
    return train, val, test


def best_threshold_by_fbeta(y_true, scores, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f_beta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
    return float(thresholds[int(np.argmax(np.nan_to_num(f_beta)))])


def operating_point(y_true, probs, threshold, c_miss, c_fa) -> dict:
    """Every number reported for a threshold, including the triage math."""
    y_true = np.asarray(y_true)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    n = len(y_true)
    flagged = tp + fp
    cost = fn * c_miss + fp * c_fa
    return {
        "threshold": float(threshold),
        "n_trades": int(n),
        "n_fails": int(tp + fn),
        "flagged": int(flagged),
        "flag_rate": float(flagged / n),
        "triage_reduction": float(1 - flagged / n),
        "fails_caught": int(tp),
        "fails_missed": int(fn),
        "false_alerts": int(fp),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "alerts_per_caught_fail": float(flagged / tp) if tp else None,
        "expected_cost_total": float(cost),
        "expected_cost_per_trade": float(cost / n),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def fit_platt(raw_scores, y) -> dict:
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(raw_scores).reshape(-1, 1), y)
    return {"method": "platt_on_logit", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-missed-fail", type=float, default=DEFAULT_COST_MISSED_FAIL)
    ap.add_argument("--cost-false-alert", type=float, default=DEFAULT_COST_FALSE_ALERT)
    args = ap.parse_args()
    c_miss, c_fa = args.cost_missed_fail, args.cost_false_alert

    t0 = time.time()
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    leaked = set(POST_SETTLEMENT_COLUMNS) & set(ALL_FEATURES)
    assert not leaked, f"Post-settlement columns used as features: {leaked}"

    print("Loading data...")
    df = engineer_features(load_data())
    train_df, val_df, test_df = time_based_split(df)
    y_train, y_val, y_test = (1 - d["Settled_On_Time"] for d in (train_df, val_df, test_df))

    split_info = {}
    for name, d, y in (("train", train_df, y_train), ("validation", val_df, y_val), ("test", test_df, y_test)):
        split_info[name] = {
            "rows": int(len(d)),
            "fail_rate": float(y.mean()),
            "start": str(d["Execution_Timestamp"].min()),
            "end": str(d["Execution_Timestamp"].max()),
            "trading_days": int(d["Execution_Timestamp"].dt.normalize().nunique()),
        }
        print(f"{name:>10}: {len(d):>7,} rows  {y.mean():.2%} fail  "
              f"{split_info[name]['start'][:10]} -> {split_info[name]['end'][:10]}")
    assert train_df["Execution_Timestamp"].max() < val_df["Execution_Timestamp"].min()
    assert val_df["Execution_Timestamp"].max() < test_df["Execution_Timestamp"].min()

    test_df.to_csv(HOLDOUT_PATH, index=False)

    X_train, X_val, X_test = train_df[ALL_FEATURES], val_df[ALL_FEATURES], test_df[ALL_FEATURES]
    scale_pos_weight = int((y_train == 0).sum()) / int((y_train == 1).sum())

    print("\n[1/3] Tuning XGBoost (class-weighted), TimeSeriesSplit CV...")
    search = RandomizedSearchCV(
        Pipeline([
            ("preprocess", build_preprocessor()),
            ("clf", XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
                                  random_state=RANDOM_STATE, n_jobs=1)),
        ]),
        {
            "clf__n_estimators": [200, 300, 400],
            "clf__max_depth": [4, 5, 6, 8],
            "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
            "clf__min_child_weight": [1, 3, 5],
        },
        n_iter=8, scoring="average_precision", cv=TimeSeriesSplit(n_splits=3),
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    search.fit(X_train, y_train)
    xgb_weighted = search.best_estimator_
    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    print(f"Best params: {best_params}")

    print("\n[2/3] Training XGBoost (SMOTE)...")
    xgb_smote = ImbPipeline([
        ("preprocess", build_preprocessor()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", XGBClassifier(**best_params, eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1)),
    ]).fit(X_train, y_train)

    print("\n[3/3] Training Random Forest baseline...")
    rf = Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=250, max_depth=14, class_weight="balanced",
                                       random_state=RANDOM_STATE, n_jobs=-1)),
    ]).fit(X_train, y_train)

    candidates = {"xgboost_weighted": xgb_weighted, "xgboost_smote": xgb_smote, "random_forest_baseline": rf}

    val_results = {}
    for name, pipe in candidates.items():
        s = pipe.predict_proba(X_val)[:, 1]
        val_results[name] = {"pr_auc": float(average_precision_score(y_val, s)),
                             "roc_auc": float(roc_auc_score(y_val, s))}
        print(f"  val {name}: PR-AUC={val_results[name]['pr_auc']:.4f} ROC-AUC={val_results[name]['roc_auc']:.4f}")

    PR_AUC_TIE_EPSILON = 0.005
    PREFERENCE_ORDER = ["xgboost_weighted", "xgboost_smote", "random_forest_baseline"]
    best_val = max(r["pr_auc"] for r in val_results.values())
    tied = [n for n in val_results if best_val - val_results[n]["pr_auc"] <= PR_AUC_TIE_EPSILON]
    best_name = next(n for n in PREFERENCE_ORDER if n in tied)
    best_pipeline = candidates[best_name]
    print(f"Selected on validation: {best_name} (tied set: {tied})")

    raw_val = best_pipeline.predict_proba(X_val)[:, 1]
    calibration = fit_platt(raw_val, y_val)
    p_val = apply_calibration(raw_val, calibration)

    cost_threshold = c_fa / (c_fa + c_miss)
    f2_threshold_val = best_threshold_by_fbeta(y_val, p_val, beta=2.0)

    raw_test = best_pipeline.predict_proba(X_test)[:, 1]
    p_test = apply_calibration(raw_test, calibration)
    base_rate = float(y_test.mean())

    test_metrics = {
        "base_fail_rate": base_rate,
        "roc_auc": float(roc_auc_score(y_test, p_test)),
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "pr_auc_random_baseline": base_rate,
        "pr_auc_lift_over_random": float(average_precision_score(y_test, p_test) / base_rate),
        "brier_raw_uncalibrated": float(brier_score_loss(y_test, raw_test)),
        "brier_calibrated": float(brier_score_loss(y_test, p_test)),
        "brier_base_rate_forecast": float(brier_score_loss(y_test, np.full(len(y_test), y_val.mean()))),
        "mean_predicted_pof": float(p_test.mean()),
    }
    test_metrics["brier_skill_score"] = 1 - test_metrics["brier_calibrated"] / test_metrics["brier_base_rate_forecast"]

    ops = {
        "cost_optimal": operating_point(y_test, p_test, cost_threshold, c_miss, c_fa),
        "f2_on_validation": operating_point(y_test, p_test, f2_threshold_val, c_miss, c_fa),
        "flag_nothing": operating_point(y_test, p_test, 1.01, c_miss, c_fa),
        "flag_everything": operating_point(y_test, p_test, -0.01, c_miss, c_fa),
    }

    sensitivity = []
    for ratio in (5, 10, 13.33, 20, 50):
        thr = 1 / (1 + ratio)
        op = operating_point(y_test, p_test, thr, ratio, 1.0)
        sensitivity.append({"cost_ratio_miss_to_alert": ratio, "threshold": thr,
                            "recall": op["recall"], "precision": op["precision"],
                            "flag_rate": op["flag_rate"]})

    print("\n=== TEST period (time-based, scored once) ===")
    for k, v in test_metrics.items():
        print(f"  {k:28s} {v:.4f}")
    for k, op in ops.items():
        print(f"  [{k}] thr={op['threshold']:.4f} recall={op['recall']:.3f} precision={op['precision']:.3f} "
              f"flagged={op['flagged']}/{op['n_trades']} ({op['flag_rate']:.1%}) "
              f"cost/trade=${op['expected_cost_per_trade']:.2f}")

    all_test = {}
    for name, pipe in candidates.items():
        s = pipe.predict_proba(X_test)[:, 1]
        all_test[name] = {"pr_auc": float(average_precision_score(y_test, s)),
                          "roc_auc": float(roc_auc_score(y_test, s))}

    frac_raw, mean_raw = calibration_curve(y_test, raw_test, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_test, p_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Perfectly calibrated")
    ax.plot(mean_raw, frac_raw, "o-", color="#9ca3af", label=f"Raw model (Brier {test_metrics['brier_raw_uncalibrated']:.4f})")
    ax.plot(mean_cal, frac_cal, "o-", color="#2563eb", lw=2, label=f"Calibrated (Brier {test_metrics['brier_calibrated']:.4f})")
    ax.set_xlabel("Mean predicted PoF (decile bins)")
    ax.set_ylabel("Observed fail rate")
    ax.set_title("Reliability: test period (time-based)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RELIABILITY_PLOT, dpi=150)
    plt.close(fig)

    grid = np.linspace(0.005, 0.6, 200)
    costs = [operating_point(y_test, p_test, t, c_miss, c_fa)["expected_cost_per_trade"] for t in grid]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grid, costs, color="#2563eb", lw=2)
    ax.axvline(cost_threshold, color="#dc2626", ls="--", label=f"Cost-optimal threshold {cost_threshold:.3f}")
    ax.axhline(ops["flag_nothing"]["expected_cost_per_trade"], color="grey", ls=":", label="No model (flag nothing)")
    ax.set_xlabel("Calibrated PoF threshold")
    ax.set_ylabel("Expected cost per trade ($)")
    ax.set_title(f"Expected cost on test period, missed fail ${c_miss:,.0f} vs false alert ${c_fa:,.0f}")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(COST_CURVE_PLOT, dpi=150)
    plt.close(fig)

    precision, recall, thresholds = precision_recall_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, recall[:-1], label="Recall", lw=2, color="#dc2626")
    ax.plot(thresholds, precision[:-1], label="Precision", lw=2, color="#2563eb")
    ax.axvline(cost_threshold, color="grey", ls="--", label=f"Cost-optimal threshold ({cost_threshold:.3f})")
    ax.set_xlabel("Calibrated PoF threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Recall / Precision vs. Threshold, test period ({best_name})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(THRESHOLD_CURVE_PLOT, dpi=150)
    plt.close(fig)

    import shap
    preprocessor = best_pipeline.named_steps["preprocess"]
    clf = best_pipeline.named_steps["clf"]
    display_names = [n.split("__")[-1] for n in preprocessor.get_feature_names_out()]
    sample = X_test.sample(n=min(3000, len(X_test)), random_state=RANDOM_STATE)
    X_s = preprocessor.transform(sample)
    shap_values = shap_values_for_positive_class(shap.TreeExplainer(clf), X_s)
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:15]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([display_names[i] for i in order][::-1], mean_abs[order][::-1], color="#2563eb")
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title(f"Global feature importance (SHAP): {best_name}")
    fig.tight_layout()
    fig.savefig(FEATURE_IMPORTANCE_PLOT, dpi=150)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(shap_values, X_s, feature_names=display_names, max_display=12, show=False)
    plt.title("SHAP beeswarm: test-period sample")
    plt.tight_layout()
    plt.savefig(SHAP_BEESWARM_PLOT, dpi=150, bbox_inches="tight")
    plt.close("all")

    grouped: dict[str, float] = {}
    for full, val in zip(preprocessor.get_feature_names_out(), mean_abs):
        short = full.split("__")[-1]
        raw = next((c for c in ALL_FEATURES if short == c or short.startswith(c + "_")), short)
        grouped[raw] = grouped.get(raw, 0.0) + float(val)

    p_train = apply_calibration(best_pipeline.predict_proba(X_train)[:, 1], calibration)
    profile = build_reference_profile(train_df, scores=p_train)
    with open(REFERENCE_PROFILE_PATH, "w") as f:
        json.dump(profile, f, indent=2)
    test_drift = compute_drift(profile, test_df, scores=p_test)
    print("\nDrift, test vs train (PSI):")
    print(test_drift.to_string(index=False))

    joblib.dump(best_pipeline, PIPELINE_PATH)
    cost_op = ops["cost_optimal"]
    metadata = {
        "selected_model": best_name,
        "split": {"method": "time_based_by_trading_day", **split_info},
        "selection": {"criterion": "validation PR-AUC (tie-break toward simpler model)",
                      "validation": val_results, "tied": tied},
        "calibration": calibration,
        "costs": {"missed_fail_usd": c_miss, "false_alert_usd": c_fa,
                  "rule": "flag iff calibrated PoF >= C_fa / (C_fa + C_miss)"},
        "alert_threshold": cost_threshold,
        "high_threshold": HIGH_TIER_THRESHOLD,
        "decision_threshold": cost_threshold,
        "test_metrics": test_metrics,
        "operating_points": ops,
        "cost_sensitivity": sensitivity,
        "triage": {
            "definition": "triage_reduction = 1 - flagged / total trades in the test period "
                          "(share of trades the ops team does NOT need to review)",
            "flagged": cost_op["flagged"], "total": cost_op["n_trades"],
            "triage_reduction": cost_op["triage_reduction"],
            "fails_caught": cost_op["fails_caught"], "fails_missed": cost_op["fails_missed"],
        },
        "metrics": {
            "threshold": cost_threshold, "recall": cost_op["recall"], "precision": cost_op["precision"],
            "roc_auc": test_metrics["roc_auc"], "pr_auc": test_metrics["pr_auc"],
            "confusion_matrix": cost_op["confusion_matrix"],
        },
        "all_candidates_test": all_test,
        "reliability": {"raw": {"mean_pred": mean_raw.tolist(), "observed": frac_raw.tolist()},
                        "calibrated": {"mean_pred": mean_cal.tolist(), "observed": frac_cal.tolist()}},
        "global_shap": {
            "by_encoded_feature": [(display_names[i], float(mean_abs[i])) for i in order],
            "by_raw_feature": sorted(grouped.items(), key=lambda kv: -kv[1]),
        },
        "drift_test_vs_train": test_drift.to_dict(orient="records"),
        "best_hyperparameters": best_params,
        "features": ALL_FEATURES,
        "n_train": int(len(train_df)), "n_val": int(len(val_df)), "n_test": int(len(test_df)),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"\nSaved pipeline, metadata, reference profile and plots to {SAVED_MODEL_DIR}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
