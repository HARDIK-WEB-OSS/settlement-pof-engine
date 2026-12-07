from __future__ import annotations

import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.model_utils import (
    explain_trade, load_metadata, load_pipeline, score_trades, score_trades_raw,
)

SOURCE = ROOT / "streaming" / "live_scored_trades.csv"
OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "snapshot.json"

RAW_FEATURES = [
    "SSI_Status", "Historical_Fail_Rate_30D", "minutes_to_cutoff", "Asset_Class",
    "Cross_Border", "Trade_Value_USD", "Settlement_Location", "day_of_week",
]

NAME_A = ["Halvern", "Corvale", "Brightmoor", "Tessaly", "Ostrand", "Merrow", "Calder", "Vantrel",
          "Ashcombe", "Rendell", "Kestrel", "Lowmont", "Fenwick", "Arlow", "Thornby", "Selwyn"]
NAME_B = ["Capital", "Securities", "Markets", "Asset Mgmt", "Partners", "Bank", "Global", "Fund Svcs"]

ISIN_PREFIX = {"DTCC": ["US"], "CREST": ["GB"], "Clearstream": ["DE", "LU"], "Euroclear": ["XS", "FR", "NL", "BE"]}
CCY = {"DTCC": ["USD"], "CREST": ["GBP", "GBP", "USD"], "Clearstream": ["EUR", "EUR", "USD"],
       "Euroclear": ["EUR", "EUR", "USD", "GBP"]}


def h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def counterparty_name(lei: str) -> str:
    v = h(lei)
    return f"{NAME_A[v % len(NAME_A)]} {NAME_B[(v // 97) % len(NAME_B)]}"


def isin_check_digit(body: str) -> str:
    digits = "".join(str(int(c, 36)) for c in body)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return str((10 - total % 10) % 10)


def make_isin(trade_id: str, csd: str) -> str:
    v = h(trade_id)
    prefixes = ISIN_PREFIX[csd]
    alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    body = prefixes[v % len(prefixes)]
    v //= 7
    for _ in range(9):
        body += alphabet[v % len(alphabet)] if body[:2] != "US" else alphabet[v % 10]
        v //= 31
    return body + isin_check_digit(body)


def currency(trade_id: str, csd: str) -> str:
    options = CCY[csd]
    return options[h(trade_id + "ccy") % len(options)]


def next_business_day(d: date) -> date:
    d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def raw_feature_of(encoded: str) -> str:
    name = encoded.split("__", 1)[1]
    for feat in RAW_FEATURES:
        if name == feat or name.startswith(feat + "_"):
            return feat
    return name


def main() -> None:
    df = pd.read_csv(SOURCE)
    pipeline = load_pipeline()
    metadata = load_metadata()

    raw = score_trades_raw(df, pipeline)
    calibrated = score_trades(df, pipeline, metadata)

    trades = []
    for i in range(len(df)):
        row = df.iloc[[i]]
        r = df.iloc[i]
        contribs = explain_trade(row, pipeline, top_n=10_000)
        grouped: dict[str, float] = {}
        for name, value in contribs:
            key = raw_feature_of(name)
            grouped[key] = grouped.get(key, 0.0) + float(value)
        p = float(np.clip(raw[i], 1e-6, 1 - 1e-6))
        raw_logit = float(np.log(p / (1 - p)))
        base = raw_logit - sum(grouped.values())
        drivers = sorted(
            ({"feature": k, "contribution": round(v, 5)} for k, v in grouped.items()),
            key=lambda d: abs(d["contribution"]), reverse=True,
        )
        exec_ts = pd.Timestamp(r["Execution_Timestamp"])
        trades.append({
            "trade_id": r["Trade_ID"],
            "counterparty_lei": r["Counterparty_LEI"],
            "asset_class": r["Asset_Class"],
            "cross_border": bool(r["Cross_Border"]),
            "execution_timestamp": exec_ts.isoformat(),
            "ssi_status": r["SSI_Status"],
            "trade_value_usd": float(r["Trade_Value_USD"]),
            "settlement_location": r["Settlement_Location"],
            "historical_fail_rate_30d": float(r["Historical_Fail_Rate_30D"]),
            "minutes_to_cutoff": int(r["minutes_to_cutoff"]),
            "snapshot_pof": round(float(calibrated[i]), 6),
            "settle_date": next_business_day(exec_ts.date()).isoformat(),
            "demo": {
                "counterparty_name": counterparty_name(r["Counterparty_LEI"]),
                "isin": make_isin(r["Trade_ID"], r["Settlement_Location"]),
                "currency": currency(r["Trade_ID"], r["Settlement_Location"]),
            },
            "shap": {"base_logit": round(base, 5), "raw_logit": round(raw_logit, 5), "drivers": drivers},
        })

    tm = metadata.get("test_metrics", {})
    cost_op = metadata.get("operating_points", {}).get("cost_optimal", {})
    model = {
        "selected_model": metadata.get("selected_model"),
        "trained_at": metadata.get("trained_at"),
        "alert_threshold": metadata.get("alert_threshold"),
        "high_threshold": metadata.get("high_threshold"),
        "calibration": metadata.get("calibration"),
        "costs": metadata.get("costs"),
        "roc_auc": tm.get("roc_auc"),
        "pr_auc": tm.get("pr_auc"),
        "pr_auc_random_baseline": tm.get("pr_auc_random_baseline"),
        "brier_calibrated": tm.get("brier_calibrated"),
        "brier_skill_score": tm.get("brier_skill_score"),
        "base_fail_rate": tm.get("base_fail_rate"),
        "recall": cost_op.get("recall"),
        "precision": cost_op.get("precision"),
        "flag_rate": cost_op.get("flag_rate"),
        "test_split": metadata.get("split", {}).get("test"),
        "drift": metadata.get("drift_test_vs_train", []),
        "global_shap": metadata.get("global_shap", {}).get("by_raw_feature", []),
    }

    desk_avg = float(df["Historical_Fail_Rate_30D"].mean())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({
            "generated_from": "streaming/live_scored_trades.csv",
            "desk_avg_fail_rate_30d": round(desk_avg, 6),
            "model": model,
            "trades": trades,
        }, f, separators=(",", ":"))
    print(f"Wrote {len(trades)} trades to {OUT}")


if __name__ == "__main__":
    main()
