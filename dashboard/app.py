"""
Streamlit Operations Control Room.

Run: streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model_utils import (  # noqa: E402
    PSI_ALERT, PSI_WARN, REFERENCE_PROFILE_PATH, SAVED_MODEL_DIR, compute_drift,
    engineer_features, explain_trade, load_metadata, load_pipeline,
)

LOG_PATH = Path(__file__).resolve().parent.parent / "streaming" / "live_scored_trades.csv"

st.set_page_config(page_title="Settlement PoF: Operations Control Room", layout="wide")


@st.cache_resource
def get_pipeline():
    return load_pipeline()


@st.cache_resource
def get_metadata():
    try:
        return load_metadata()
    except FileNotFoundError:
        return {}


@st.cache_resource
def get_reference_profile():
    if not REFERENCE_PROFILE_PATH.exists():
        return None
    with open(REFERENCE_PROFILE_PATH) as f:
        return json.load(f)


@st.cache_data(ttl=2)
def read_log() -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(LOG_PATH, parse_dates=["Execution_Timestamp", "scored_at"])


def risk_style(row: pd.Series) -> list[str]:
    color = {
        "HIGH": "background-color: rgba(220, 38, 38, 0.18)",
        "MEDIUM": "background-color: rgba(217, 119, 6, 0.18)",
    }.get(row["risk_flag"], "background-color: rgba(22, 163, 74, 0.10)")
    return [color] * len(row)


def pct(x, d=1):
    return "n/a" if x is None else f"{x:.{d}%}"


st.title("Settlement PoF: Operations Control Room")
st.caption("T+1 settlement fail-risk triage · synthetic demo data · PoF values are calibrated probabilities")

metadata = get_metadata()
tm = metadata.get("test_metrics", {})
ops = metadata.get("operating_points", {})
cost_op = ops.get("cost_optimal", {})
alert_thr = metadata.get("alert_threshold")
high_thr = metadata.get("high_threshold")

model_ready = True
try:
    pipeline = get_pipeline()
except FileNotFoundError as e:
    model_ready = False
    st.error(str(e))

df = read_log()

with st.sidebar:
    st.header("Model")
    st.caption(f"Selected: **{metadata.get('selected_model', 'n/a')}**")
    if alert_thr is not None:
        st.caption(f"Alert threshold (cost-optimal): **PoF ≥ {alert_thr:.3f}**")
        st.caption(f"HIGH tier: **PoF ≥ {high_thr:.2f}**")
    costs = metadata.get("costs", {})
    if costs:
        st.caption(f"Stated costs: missed fail **${costs['missed_fail_usd']:,.0f}** · "
                   f"false alert **${costs['false_alert_usd']:,.0f}**")
    st.divider()
    auto_refresh = st.checkbox("Auto-refresh live feed", value=False,
                               help="Turn on when trade_simulator.py is streaming locally.")
    refresh_secs = st.slider("Refresh interval (s)", 2, 10, 3)

tab_live, tab_card, tab_explain, tab_drift = st.tabs(
    ["Live triage", "Model card", "Explainability", "Drift"]
)

with tab_live:
    if df.empty:
        st.info(
            "No scored trades yet. In separate terminals, start the API "
            "(`uvicorn api.main:app --port 8000`) and the simulator "
            "(`python streaming/trade_simulator.py`), then reload this page."
        )
    else:
        queue = df[df["risk_flag"].isin(["HIGH", "MEDIUM"])]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trades scored", f"{len(df):,}")
        c2.metric("Alert queue (HIGH + MEDIUM)", f"{len(queue):,}",
                  help="Trades at or above the cost-optimal alert threshold.")
        c3.metric("Expected fails in queue", f"{queue['pof_score'].sum():.1f}",
                  help="Sum of calibrated PoF over the queue. This is only meaningful because "
                       "scores are calibrated probabilities.")
        c4.metric("Expected fails outside queue", f"{df.loc[~df.index.isin(queue.index), 'pof_score'].sum():.1f}",
                  help="Expected misses: fails the model would not alert on.")

        f1, f2, f3 = st.columns(3)
        sel_flag = f1.multiselect("Risk flag", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
        asset_classes = sorted(df["Asset_Class"].unique())
        sel_asset = f2.multiselect("Asset class", asset_classes, default=asset_classes)
        ssi_statuses = sorted(df["SSI_Status"].unique())
        sel_ssi = f3.multiselect("SSI status", ssi_statuses, default=ssi_statuses)

        filtered = df[
            df["risk_flag"].isin(sel_flag) & df["Asset_Class"].isin(sel_asset) & df["SSI_Status"].isin(sel_ssi)
        ].sort_values("pof_score", ascending=False)

        st.subheader(f"Scored trades ({len(filtered):,} shown)")
        display_cols = [
            "Trade_ID", "Counterparty_LEI", "Asset_Class", "SSI_Status", "Cross_Border",
            "Trade_Value_USD", "Settlement_Location", "Historical_Fail_Rate_30D",
            "pof_score", "risk_flag",
        ]
        display_df = filtered[display_cols].copy()
        display_df["Trade_Value_USD"] = display_df["Trade_Value_USD"].round(0)
        display_df["pof_score"] = display_df["pof_score"].round(4)
        st.dataframe(display_df.style.apply(risk_style, axis=1), width="stretch", height=380)

        st.subheader("Why did this trade score what it did? (per-trade SHAP)")
        if len(filtered) == 0:
            st.write("No trades match the current filters.")
        else:
            selected_id = st.selectbox("Trade_ID", filtered["Trade_ID"])
            row = filtered[filtered["Trade_ID"] == selected_id].iloc[[0]]
            left, right = st.columns([1, 1.5])
            with left:
                st.metric("Calibrated PoF", f"{row['pof_score'].iloc[0]:.3f}")
                st.metric("Risk flag", row["risk_flag"].iloc[0])
                st.write(row[["Asset_Class", "SSI_Status", "Cross_Border", "Settlement_Location",
                              "Trade_Value_USD", "Historical_Fail_Rate_30D"]].iloc[0].astype(str).rename("value").to_frame())
            with right:
                if model_ready:
                    contributions = explain_trade(row, pipeline, top_n=8)
                    names = [c[0].split("__")[-1] for c in contributions][::-1]
                    values = [float(c[1]) for c in contributions][::-1]
                    fig, ax = plt.subplots(figsize=(6, 4))
                    ax.barh(names, values, color=["#dc2626" if v > 0 else "#16a34a" for v in values])
                    ax.axvline(0, color="black", linewidth=0.8)
                    ax.set_xlabel("SHAP contribution (log-odds, exact TreeSHAP)")
                    ax.set_title(f"Top drivers for PoF {row['pof_score'].iloc[0]:.3f}")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    st.caption("Red pushes fail risk up, green pushes it down. Contributions are on the "
                               "model's log-odds scale. Calibration is monotonic, so it never flips a "
                               "driver's direction.")
                else:
                    st.warning("Model not loaded, so no explanation is available.")

with tab_card:
    if not tm:
        st.warning("Model metadata predates the time-based evaluation. Re-run `python ml/train_model.py`.")
    else:
        split = metadata["split"]
        st.markdown(
            f"**Evaluation: time-based split by trading day.** Train "
            f"`{split['train']['start'][:10]} → {split['train']['end'][:10]}` "
            f"({split['train']['rows']:,} trades) · validation "
            f"`{split['validation']['start'][:10]} → {split['validation']['end'][:10]}` "
            f"({split['validation']['rows']:,}) · **test** "
            f"`{split['test']['start'][:10]} → {split['test']['end'][:10]}` "
            f"({split['test']['rows']:,}). Model selection, calibration and the threshold use "
            f"validation only. Test is scored once."
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Base fail rate (test)", pct(tm["base_fail_rate"], 2))
        m2.metric("PR-AUC", f"{tm['pr_auc']:.3f}",
                  help=f"Random classifier = base rate = {tm['pr_auc_random_baseline']:.3f} "
                       f"({tm['pr_auc_lift_over_random']:.1f}x lift)")
        m3.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
        m4.metric("Brier (calibrated)", f"{tm['brier_calibrated']:.4f}",
                  help=f"Raw model: {tm['brier_raw_uncalibrated']:.4f}. Always predicting the base rate: "
                       f"{tm['brier_base_rate_forecast']:.4f}.")
        m5.metric("Brier skill score", f"{tm['brier_skill_score']:.3f}",
                  help="1 − Brier / Brier(base-rate forecast). Above 0 means better than predicting the average.")

        st.subheader("Calibration")
        rel = metadata["reliability"]
        cl, cr = st.columns([1, 1])
        with cl:
            fig, ax = plt.subplots(figsize=(5, 4.5))
            lim = max(max(rel["calibrated"]["mean_pred"]), max(rel["calibrated"]["observed"])) * 1.15
            ax.plot([0, lim], [0, lim], "--", color="grey", lw=1, label="Perfect")
            ax.plot(rel["calibrated"]["mean_pred"], rel["calibrated"]["observed"], "o-", color="#2563eb",
                    lw=2, label="Calibrated PoF")
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_xlabel("Mean predicted PoF (decile bin)")
            ax.set_ylabel("Observed fail rate")
            ax.set_title("Reliability: test period")
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with cr:
            st.markdown(
                f"The raw XGBoost output is trained with `scale_pos_weight` and overstates risk about "
                f"7x on average (Brier **{tm['brier_raw_uncalibrated']:.3f}**). Platt scaling on the logit, fit on "
                f"the validation period, maps it back to real probabilities (Brier "
                f"**{tm['brier_calibrated']:.4f}**, mean predicted PoF **{tm['mean_predicted_pof']:.2%}** vs "
                f"observed **{tm['base_fail_rate']:.2%}**). The mapping is monotonic, so ROC-AUC and "
                f"PR-AUC are unchanged."
            )
            if (SAVED_MODEL_DIR / "reliability_plot.png").exists():
                with st.expander("Raw vs calibrated (full-scale plot)"):
                    st.image(str(SAVED_MODEL_DIR / "reliability_plot.png"))

        st.subheader("Threshold from stated costs")
        c = metadata["costs"]
        st.markdown(
            f"Stated costs: missed fail = **${c['missed_fail_usd']:,.0f}**, false alert = "
            f"**${c['false_alert_usd']:,.0f}**. With calibrated probabilities, the expected-cost-minimizing "
            f"rule is: alert when PoF × ${c['missed_fail_usd']:,.0f} > ${c['false_alert_usd']:,.0f}. "
            f"That gives threshold = {c['false_alert_usd']:,.0f} / "
            f"({c['false_alert_usd']:,.0f} + {c['missed_fail_usd']:,.0f}) = **{alert_thr:.4f}**."
        )
        rows = []
        labels = {"cost_optimal": "Cost-optimal (deployed)", "f2_on_validation": "F2-max (old rule, chosen on val)",
                  "flag_nothing": "No model: review nothing", "flag_everything": "Review every trade"}
        for k, lab in labels.items():
            op = ops[k]
            rows.append({
                "Policy": lab, "Threshold": None if k.startswith("flag_") else round(op["threshold"], 4),
                "Recall": pct(op["recall"]), "Precision": pct(op["precision"]),
                "Trades flagged": f"{op['flagged']:,} ({op['flag_rate']:.1%})",
                "Fails missed": f"{op['fails_missed']:,}",
                "Expected cost / trade": f"${op['expected_cost_per_trade']:.2f}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if (SAVED_MODEL_DIR / "cost_curve.png").exists():
            st.image(str(SAVED_MODEL_DIR / "cost_curve.png"))

        sens = pd.DataFrame(metadata["cost_sensitivity"])
        sens["cost_ratio_miss_to_alert"] = sens["cost_ratio_miss_to_alert"].map(lambda r: f"{r:g} : 1")
        for col in ("recall", "precision", "flag_rate"):
            sens[col] = sens[col].map(pct)
        sens["threshold"] = sens["threshold"].round(4)
        with st.expander("Sensitivity: how the threshold moves with the cost ratio"):
            st.dataframe(sens.rename(columns={"cost_ratio_miss_to_alert": "Missed-fail : false-alert cost",
                                              "flag_rate": "share of trades flagged"}),
                         hide_index=True, width="stretch")

        st.subheader("How the triage reduction is computed")
        tri = metadata["triage"]
        st.markdown(
            f"Triage reduction = 1 − flagged / total = 1 − {tri['flagged']:,} / {tri['total']:,} = "
            f"**{tri['triage_reduction']:.1%}** of test-period trades do not need manual review. "
            f"The cost is that **{tri['fails_missed']:,} of {tri['fails_caught'] + tri['fails_missed']:,}** "
            f"actual fails ({tri['fails_missed'] / (tri['fails_caught'] + tri['fails_missed']):.0%}) are "
            f"outside the queue. The number is only meaningful alongside recall. Flagging nothing gives a "
            f"100% \"reduction\"."
        )

with tab_explain:
    gs = metadata.get("global_shap")
    if not gs:
        st.info("Re-run training to generate global SHAP values.")
    else:
        st.markdown("Mean |SHAP| over a 3,000-trade sample from the test period, on the log-odds scale. "
                    "One-hot columns are summed back into their source field.")
        g = pd.DataFrame(gs["by_raw_feature"], columns=["feature", "mean_abs_shap"])
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.barh(g["feature"][::-1], g["mean_abs_shap"][::-1], color="#2563eb")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if (SAVED_MODEL_DIR / "shap_beeswarm.png").exists():
            st.image(str(SAVED_MODEL_DIR / "shap_beeswarm.png"),
                     caption="Beeswarm: each dot is a trade. Colour is the feature value, and x shows how much "
                             "it pushed fail risk.")
        st.caption("`day_of_week` has no causal link to the label in the generator. It is kept as a "
                   "noise control and should rank near the bottom.")

with tab_drift:
    profile = get_reference_profile()
    if profile is None:
        st.info("No reference profile found. Re-run `python ml/train_model.py`.")
    elif df.empty:
        st.info("No scored trades to compare yet.")
    else:
        st.markdown(
            f"Population Stability Index of the scored-trade log against the **training period**. "
            f"Bands: < {PSI_WARN} OK · {PSI_WARN}–{PSI_ALERT} WARN · ≥ {PSI_ALERT} ALERT. "
            f"With only a few hundred live trades, PSI is noisy. Read it as a smoke alarm, not a test."
        )
        live = engineer_features(df)
        inject = st.checkbox("Demo: inject a synthetic shift (3x more Missing SSIs, trade values ×4)",
                             value=False, key="inject_drift")
        if inject:
            rng = np.random.default_rng(0)
            live = live.copy()
            flip = rng.random(len(live)) < 0.12
            live.loc[flip, "SSI_Status"] = "Missing"
            live["Trade_Value_USD"] = live["Trade_Value_USD"] * 4
        drift = compute_drift(profile, live, scores=None if inject else df["pof_score"].to_numpy())
        n_alert = int((drift["status"] == "ALERT").sum())
        n_warn = int((drift["status"] == "WARN").sum())
        d1, d2, d3 = st.columns(3)
        d1.metric("Live trades compared", f"{len(live):,}")
        d2.metric("Features in ALERT", n_alert)
        d3.metric("Features in WARN", n_warn)
        st.dataframe(
            drift.style.apply(lambda r: [
                "background-color: rgba(220,38,38,0.18)" if r["status"] == "ALERT" else
                "background-color: rgba(217,119,6,0.18)" if r["status"] == "WARN" else ""
            ] * len(r), axis=1).format({"psi": "{:.4f}"}),
            hide_index=True, width="stretch",
        )
        baseline = metadata.get("drift_test_vs_train")
        if baseline:
            with st.expander("Reference: PSI of the full 40k test period vs. training"):
                st.dataframe(pd.DataFrame(baseline).style.format({"psi": "{:.4f}"}),
                             hide_index=True, width="stretch")

st.caption(f"Last updated: {pd.Timestamp.now(tz='UTC').strftime('%H:%M:%S')} UTC")

if auto_refresh:
    time.sleep(refresh_secs)
    st.rerun()
