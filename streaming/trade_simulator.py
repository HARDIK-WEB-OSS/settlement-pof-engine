"""
Simulates a live trade execution feed hitting the PoF scoring API.

Samples from the untouched holdout test set by default (falling back to
fresh on-the-fly synthetic trades if the holdout file or --source synthetic
is requested), strips the target label, and POSTs each trade to /score_trade
at a configurable interval. Each response is appended to
streaming/live_scored_trades.csv, which dashboard/app.py reads from.

Run (after the API is up): python streaming/trade_simulator.py
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.generate_synthetic_data import generate_synthetic_trades  # noqa: E402

STREAM_DIR = Path(__file__).resolve().parent
HOLDOUT_PATH = STREAM_DIR.parent / "data" / "holdout_test_set.csv"
LOG_PATH = STREAM_DIR / "live_scored_trades.csv"

# raw (Title_Case) column -> API payload (snake_case) field
PAYLOAD_COLUMNS = {
    "Trade_ID": "trade_id",
    "Counterparty_LEI": "counterparty_lei",
    "Asset_Class": "asset_class",
    "Cross_Border": "cross_border",
    "Execution_Timestamp": "execution_timestamp",
    "SSI_Status": "ssi_status",
    "Trade_Value_USD": "trade_value_usd",
    "Settlement_Location": "settlement_location",
    "Historical_Fail_Rate_30D": "historical_fail_rate_30d",
}


def load_source_trades(n: int, source: str) -> pd.DataFrame:
    """Source trades from the true holdout set when available (so the model
    never "saw" these rows during training -- the most realistic simulation)
    falling back to fresh synthetic generation otherwise."""
    if source == "holdout" and HOLDOUT_PATH.exists():
        df = pd.read_csv(HOLDOUT_PATH, parse_dates=["Execution_Timestamp"])
        return df.sample(n=min(n, len(df))).reset_index(drop=True)
    if source == "holdout":
        print(f"[trade_simulator] Holdout set not found at {HOLDOUT_PATH} -- "
              f"generating fresh synthetic trades instead. (Run ml/train_model.py to create it.)")
    rng = np.random.default_rng()
    return generate_synthetic_trades(n, rng=rng).reset_index(drop=True)


def to_payload(row: pd.Series) -> dict:
    """Strip the target label and map to the API's snake_case schema. Only
    PAYLOAD_COLUMNS are sent -- Settled_On_Time (if present) is never sent,
    since a real execution venue feed would not know the outcome yet."""
    payload = {}
    for raw_col, api_field in PAYLOAD_COLUMNS.items():
        value = row[raw_col]
        if raw_col == "Execution_Timestamp":
            value = pd.Timestamp(value).isoformat()
        elif raw_col == "Cross_Border":
            value = bool(value)
        elif raw_col in ("Trade_Value_USD", "Historical_Fail_Rate_30D"):
            value = float(value)
        payload[api_field] = value
    return payload


def append_log_row(row: pd.Series, pof_score: float, risk_flag: str) -> None:
    log_row = row.to_dict()
    log_row["pof_score"] = pof_score
    log_row["risk_flag"] = risk_flag
    log_row["scored_at"] = pd.Timestamp.now(tz="UTC").isoformat()

    file_exists = LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(log_row)


def main():
    parser = argparse.ArgumentParser(description="Simulate a live trade feed against the PoF scoring API.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between trades")
    parser.add_argument("--num-trades", type=int, default=200)
    parser.add_argument("--source", choices=["holdout", "synthetic"], default="holdout")
    parser.add_argument("--reset-log", action="store_true", help="Clear the live log before starting")
    args = parser.parse_args()

    if args.reset_log and LOG_PATH.exists():
        LOG_PATH.unlink()

    trades = load_source_trades(args.num_trades, args.source)
    print(f"[trade_simulator] Streaming {len(trades)} trades to {args.api_url}/score_trade "
          f"every {args.interval}s (source={args.source})...")

    scored, errors = 0, 0
    for _, row in trades.iterrows():
        payload = to_payload(row)
        try:
            resp = requests.post(f"{args.api_url}/score_trade", json=payload, timeout=5)
            resp.raise_for_status()
            result = resp.json()
            append_log_row(row, result["pof_score"], result["risk_flag"])
            scored += 1
            flag = result["risk_flag"]
            marker = "[HIGH]" if flag == "HIGH" else ("[MED] " if flag == "MEDIUM" else "[low] ")
            print(f"{marker} {result['trade_id']}  PoF={result['pof_score']:.3f}")
        except requests.exceptions.RequestException as e:
            errors += 1
            print(f"[trade_simulator] Could not reach API at {args.api_url} -- "
                  f"is `uvicorn api.main:app` running? ({e})")
        time.sleep(args.interval)

    print(f"[trade_simulator] Done. Scored {scored} trades, {errors} errors. Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
