"""
Operations Control Room -- Streamlit dashboard for the Settlement PoF Engine.

Run: streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model_utils import explain_trade, load_metadata, load_pipeline  # noqa: E402

LOG_PATH = Path(__file__).resolve().parent.parent / "streaming" / "live_scored_trades.csv"

st.set_page_config(page_title="Settlement PoF — Operations Control Room", layout="wide")


@st.cache_resource
def get_pipeline():
    return load_pipeline()


@st.cache_resource
def get_metadata():
    try:
        return load_metadata()
    except FileNotFoundError:
        return {}


@st.cache_data(ttl=2)
def read_log() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(LOG_PATH, parse_dates=["Execution_Timestamp", "scored_at"])


def risk_style(row: pd.Series) -> list[str]:
    if row["pof_score"] > 0.85:
        color = "background-color: rgba(220, 38, 38, 0.18)"
    elif row["pof_score"] > 0.5:
        color = "background-color: rgba(217, 119, 6, 0.18)"
    else:
        color = "background-color: rgba(22, 163, 74, 0.15)"
    return [color] * len(row)


st.title("Settlement PoF — Operations Control Room")
st.caption("Real-time T+1 settlement fail risk monitoring · synthetic demo data")

metadata = get_metadata()

model_ready = True
try:
    pipeline = get_pipeline()
except FileNotFoundError as e:
    model_ready = False
    st.error(str(e))

df = read_log()

if df.empty:
    st.info(
        "No scored trades yet. In separate terminals, start the API "
        "(`uvicorn api.main:app --port 8000`) and the simulator "
        "(`python streaming/trade_simulator.py`), then reload this page."
    )
    st.stop()

today = pd.Timestamp.now(tz="UTC").normalize()
scored_today = df[df["scored_at"].dt.tz_convert("UTC").dt.normalize() == today]

# ---------------------------------------------------------------------------
# KPI tiles
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Trades scored today", f"{len(scored_today):,}")

high_risk = df[df["risk_flag"] == "HIGH"]
col2.metric("High-risk flagged", f"{len(high_risk):,}")

# Illustrative only -- NOT a real CSDR penalty computation. Assumes every
# HIGH-flagged trade is caught and remediated by ops before it would have
# failed, avoiding a flat 0.5bp-of-trade-value penalty. Real CSDR penalty
# rates vary by instrument liquidity and are computed per business day late;
# this is a rough stand-in for "why catching these early is worth something."
ILLUSTRATIVE_PENALTY_RATE = 0.00005
exposure_avoided = (high_risk["Trade_Value_USD"] * ILLUSTRATIVE_PENALTY_RATE).sum()
col3.metric(
    "Est. CSDR penalty exposure avoided", f"${exposure_avoided:,.0f}",
    help="Illustrative only: assumes every HIGH-flagged trade is remediated before failing, "
         "at a flat 0.5bp-of-trade-value assumed penalty rate. Not a regulatory calculation.",
)

model_recall = metadata.get("metrics", {}).get("recall")
col4.metric("Model recall (holdout)", f"{model_recall:.1%}" if model_recall else "n/a",
            help="Recall on the true held-out test set at the trained decision threshold.")

st.divider()

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    asset_classes = sorted(df["Asset_Class"].unique())
    ssi_statuses = sorted(df["SSI_Status"].unique())
    counterparties = sorted(df["Counterparty_LEI"].unique())

    sel_asset = st.multiselect("Asset class", asset_classes, default=asset_classes)
    sel_ssi = st.multiselect("SSI status", ssi_statuses, default=ssi_statuses)
    sel_cp = st.multiselect("Counterparty LEI", counterparties, default=counterparties)

    st.divider()
    st.caption(f"Selected model: **{metadata.get('selected_model', 'n/a')}**")
    st.caption(f"Decision threshold: **{metadata.get('decision_threshold', 0):.3f}**")
    st.divider()
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    refresh_secs = st.slider("Refresh interval (s)", 2, 10, 3)

filtered = df[
    df["Asset_Class"].isin(sel_asset)
    & df["SSI_Status"].isin(sel_ssi)
    & df["Counterparty_LEI"].isin(sel_cp)
].sort_values("pof_score", ascending=False)

# ---------------------------------------------------------------------------
# Main table
# ---------------------------------------------------------------------------
st.subheader(f"Live scored trades ({len(filtered):,} shown)")
display_cols = [
    "Trade_ID", "Counterparty_LEI", "Asset_Class", "SSI_Status",
    "Cross_Border", "Trade_Value_USD", "Settlement_Location",
    "pof_score", "risk_flag", "scored_at",
]
display_df = filtered[display_cols].copy()
display_df["Trade_Value_USD"] = display_df["Trade_Value_USD"].round(0)
display_df["pof_score"] = display_df["pof_score"].round(4)

st.dataframe(display_df.style.apply(risk_style, axis=1), width="stretch", height=420)

st.divider()

# ---------------------------------------------------------------------------
# Drill-down
# ---------------------------------------------------------------------------
st.subheader("Trade drill-down")
if len(filtered) == 0:
    st.write("No trades match the current filters.")
else:
    selected_id = st.selectbox("Select a Trade_ID to inspect", filtered["Trade_ID"])
    row = filtered[filtered["Trade_ID"] == selected_id].iloc[[0]]

    left, right = st.columns([1, 1.4])
    with left:
        st.metric("PoF score", f"{row['pof_score'].iloc[0]:.3f}")
        st.metric("Risk flag", row["risk_flag"].iloc[0])
        info = row[[
            "Asset_Class", "SSI_Status", "Cross_Border", "Settlement_Location",
            "Trade_Value_USD", "Historical_Fail_Rate_30D",
        ]].iloc[0]
        st.write(info.rename("value").to_frame())

    with right:
        if model_ready:
            contributions = explain_trade(row, pipeline, top_n=8)
            names = [c[0].split("__")[-1] for c in contributions][::-1]
            values = [c[1] for c in contributions][::-1]
            colors = ["#dc2626" if v > 0 else "#16a34a" for v in values]

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(names, values, color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Contribution to PoF (SHAP-style, XGBoost pred_contribs)")
            ax.set_title(f"Why this trade scored {row['pof_score'].iloc[0]:.3f}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Red bars push PoF higher, green bars push it lower.")
        else:
            st.warning("Model not loaded -- cannot compute drill-down explanation.")

st.caption(f"Last updated: {pd.Timestamp.now(tz='UTC').strftime('%H:%M:%S')} UTC")

# Vanilla-Streamlit auto-refresh: reruns the whole script on a timer. Simple
# and dependency-free (per requirements.txt), at the cost of a blocking
# sleep in the script thread. For a production dashboard, a WebSocket push
# or the `streamlit-autorefresh` component would be more efficient.
if auto_refresh:
    time.sleep(refresh_secs)
    st.rerun()
