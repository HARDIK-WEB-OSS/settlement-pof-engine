"""
Synthetic post-trade dataset generator for the Settlement PoF Engine.

Generates a fully synthetic securities trade dataset used to train a model
that predicts Probability of Failure (PoF) before the T+1 settlement cutoff.

IMPORTANT: every identifier here (LEIs, counterparties) is fabricated for
this demo -- none of it corresponds to real registered legal entities. The
"fail probability" logic below is a hand-built simulator, not a real
industry model. It's designed so that a few known-important signals (SSI
status, counterparty history, timing pressure) are genuinely predictive,
so a downstream ML model has real signal to learn and its feature
importances can be sanity-checked against the business logic that
generated the data.

Run: python data/generate_synthetic_data.py
"""
from __future__ import annotations

import string
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model_utils import SDA_CUTOFF_HOUR, SDA_CUTOFF_MINUTE  # noqa: E402

RNG_SEED = 42
N_TRADES = 200_000
N_COUNTERPARTIES = 150
TARGET_FAIL_RATE = 0.045  # calibrated midpoint of the spec's 3-6% band

ASSET_CLASSES = ["Equity", "Corporate_Debt", "ETF", "Sovereign_Bond"]
ASSET_CLASS_WEIGHTS = [0.42, 0.23, 0.20, 0.15]

SSI_STATUSES = ["Verified", "Unverified", "Missing"]
SSI_WEIGHTS = [0.80, 0.15, 0.05]

SETTLEMENT_LOCATIONS = ["DTCC", "Euroclear", "Clearstream", "CREST"]
SETTLEMENT_LOCATION_WEIGHTS = [0.55, 0.22, 0.15, 0.08]

MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE = 9, 30
MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE = 16, 0

DATA_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = DATA_DIR / "trades_dataset.csv"


def _generate_synthetic_leis(n: int, rng: np.random.Generator) -> list[str]:
    """20-char alphanumeric strings loosely shaped like ISO 17442 LEIs.
    NOT valid registered LEIs -- fabricated for this demo only."""
    lou_prefixes = ["5299", "7245", "2138", "5493", "8156", "9695", "3454", "6299"]
    charset = list(string.ascii_uppercase + string.digits)
    leis: set[str] = set()
    while len(leis) < n:
        prefix = rng.choice(lou_prefixes)
        mid = "".join(rng.choice(charset, size=14))
        checksum = "".join(rng.choice(list(string.digits), size=2))
        leis.add(f"{prefix}{mid}{checksum}")
    return sorted(leis)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(raw_logit: np.ndarray, target_rate: float,
                          lo: float = -12.0, hi: float = 6.0, iters: int = 60) -> float:
    """Bisection search for the intercept b such that mean(sigmoid(raw+b))
    hits target_rate. This avoids hand-tuning the label distribution by
    trial and error -- the weights below encode *relative* risk, and this
    search finds the base rate that matches the spec exactly."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        rate = _sigmoid(raw_logit + mid).mean()
        if rate > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_synthetic_trades(n_trades: int, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Generate `n_trades` synthetic post-trade records.

    Used both for the main 200k-row training dataset and for on-the-fly
    sampling in streaming/trade_simulator.py, so the two never drift apart.
    """
    if rng is None:
        rng = np.random.default_rng()

    counterparty_ids = _generate_synthetic_leis(N_COUNTERPARTIES, rng)
    # Most counterparties are operationally clean; a long right tail carries
    # most of the fail risk -- mirrors the real-world concentration of
    # operational risk among a handful of chronically troublesome counterparties.
    counterparty_risk = rng.beta(a=1.4, b=22.0, size=N_COUNTERPARTIES)

    # Trade volume is also concentrated, not uniform, across counterparties.
    volume_weights = rng.dirichlet(alpha=np.full(N_COUNTERPARTIES, 0.6))
    counterparty_idx = rng.choice(N_COUNTERPARTIES, size=n_trades, p=volume_weights)
    counterparty_lei = np.array(counterparty_ids)[counterparty_idx]
    counterparty_base_risk = counterparty_risk[counterparty_idx]

    asset_class = rng.choice(ASSET_CLASSES, size=n_trades, p=ASSET_CLASS_WEIGHTS)
    cross_border = rng.random(n_trades) < 0.28
    ssi_status = rng.choice(SSI_STATUSES, size=n_trades, p=SSI_WEIGHTS)
    settlement_location = rng.choice(SETTLEMENT_LOCATIONS, size=n_trades, p=SETTLEMENT_LOCATION_WEIGHTS)

    trade_value_usd = np.round(rng.lognormal(mean=13.3, sigma=1.15, size=n_trades), 2)

    business_days = pd.bdate_range(start="2026-01-02", periods=90)
    trade_days = rng.choice(business_days.values, size=n_trades)
    open_minutes = MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE
    close_minutes = MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MINUTE
    minutes_after_open = rng.integers(0, close_minutes - open_minutes + 1, size=n_trades)
    execution_timestamps = pd.to_datetime(trade_days) + pd.to_timedelta(
        open_minutes + minutes_after_open, unit="m"
    )

    cutoff_minutes_from_open = SDA_CUTOFF_HOUR * 60 + SDA_CUTOFF_MINUTE - open_minutes
    minutes_to_cutoff = cutoff_minutes_from_open - minutes_after_open

    # Per-trade Historical_Fail_Rate_30D: the counterparty's latent riskiness
    # plus a little trade-to-trade noise (a real rolling 30D metric wouldn't
    # be bit-identical across every trade from the same counterparty).
    historical_fail_rate_30d = np.clip(
        counterparty_base_risk + rng.normal(0, 0.015, size=n_trades), 0.0, 1.0
    )

    ssi_missing = (ssi_status == "Missing").astype(float)
    ssi_unverified = (ssi_status == "Unverified").astype(float)
    cross_border_etf = (cross_border & (asset_class == "ETF")).astype(float)
    cutoff_range = minutes_to_cutoff.max() - minutes_to_cutoff.min()
    if cutoff_range > 0:
        late_pressure = 1.0 - (minutes_to_cutoff - minutes_to_cutoff.min()) / cutoff_range
    else:
        # Degenerate case (e.g. n_trades=1, so there's only one execution
        # time and no range to normalize against): fall back to a neutral
        # mid-level of time pressure rather than dividing by zero.
        late_pressure = np.full(n_trades, 0.5)

    # Weighted combination -> logit. SSI_Status and Historical_Fail_Rate_30D
    # dominate by design (see README "Results" for the trained model's
    # feature importances validating against this business logic).
    raw_logit = (
        3.6 * ssi_missing
        + 1.4 * ssi_unverified
        + 10.0 * historical_fail_rate_30d
        + 1.3 * cross_border_etf
        + 1.1 * late_pressure
        + rng.normal(0, 0.3, size=n_trades)
    )
    intercept = _calibrate_intercept(raw_logit, TARGET_FAIL_RATE)
    fail_prob = _sigmoid(raw_logit + intercept)
    fail_label = (rng.random(n_trades) < fail_prob).astype(int)
    settled_on_time = 1 - fail_label

    trade_ids = [str(uuid.uuid4()) for _ in range(n_trades)]

    df = pd.DataFrame({
        "Trade_ID": trade_ids,
        "Counterparty_LEI": counterparty_lei,
        "Asset_Class": asset_class,
        "Cross_Border": cross_border,
        "Execution_Timestamp": execution_timestamps,
        "SSI_Status": ssi_status,
        "Trade_Value_USD": trade_value_usd,
        "Settlement_Location": settlement_location,
        "Historical_Fail_Rate_30D": np.round(historical_fail_rate_30d, 4),
        "minutes_to_cutoff": minutes_to_cutoff,
        "Settled_On_Time": settled_on_time,
    })
    return df


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    df = generate_synthetic_trades(N_TRADES, rng=rng)

    fail_rate = 1 - df["Settled_On_Time"].mean()
    print(f"Generated {len(df):,} synthetic trades")
    print(f"Overall fail rate: {fail_rate:.2%}  (target band: 3-6%)")
    print()
    print("Fail rate by SSI_Status:")
    print((1 - df.groupby("SSI_Status")["Settled_On_Time"].mean()).sort_values(ascending=False).to_string())
    print()
    is_cb_etf = df["Cross_Border"] & (df["Asset_Class"] == "ETF")
    print("Fail rate, cross-border ETF vs. rest:")
    print((1 - df.groupby(is_cb_etf)["Settled_On_Time"].mean()).to_string())
    print()
    corr = df["Historical_Fail_Rate_30D"].corr(1 - df["Settled_On_Time"])
    print(f"Correlation(Historical_Fail_Rate_30D, Fail): {corr:.3f}")
    print()
    print("Trade_Value_USD summary:")
    print(df["Trade_Value_USD"].describe().to_string())

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
