# Settlement PoF Engine

Predicts the **Probability of Failure (PoF)** of a securities trade before its
T+1 settlement cutoff, so post-trade ops can triage the highest-risk trades
*before* they fail — rather than finding out from a break report the next
morning.

> **This is a portfolio/demo project.** All trade, counterparty, and LEI data
> is synthetically generated (see `data/generate_synthetic_data.py`). No real
> market, counterparty, or regulatory data is used anywhere in this repo.

---

## 1. Problem statement

Since the US moved equities and corporate/municipal bonds from T+2 to a
**T+1** settlement cycle on May 28, 2024, the operational window to catch and
fix a bad trade before it fails has roughly halved. Industry guidance built
around that transition centers on **Same-Day Affirmation (SDA)**: DTCC's
cutoff for affirming an institutional trade is **9:00 PM ET on trade date**
— miss that, and there's no same-day buffer left to resolve a matching or
standing-settlement-instruction (SSI) exception before the overnight T+1
settlement batch runs.

In the EU, **CSDR** (the Central Securities Depositories Regulation) has
imposed mandatory cash penalties on settlement fails since February 2022,
independent of the separately-debated (and still not fully activated)
mandatory buy-in regime, which was revised under the 2023 "CSDR Refit" and is
being reconsidered again alongside the EU's own move toward a shorter
settlement cycle. Whatever the exact penalty regime, the operational shape of
the problem is the same everywhere: **a missed fail costs real money and
regulatory attention; catching it early costs an analyst a few minutes.**

That asymmetry is the design center of this project: it explicitly optimizes
for **recall on the failure class**, not overall accuracy.

## 2. Architecture

```
                      ┌─────────────────────────┐
                      │ generate_synthetic_data │  (200k synthetic trades,
                      │        (data/)          │   business-logic-driven
                      └────────────┬────────────┘   fail probability)
                                   │ trades_dataset.csv
                                   ▼
                      ┌─────────────────────────┐
                      │      train_model.py     │  time-based split, 3-way
                      │          (ml/)          │  comparison, calibration,
                      └────────────┬────────────┘  cost threshold, SHAP, drift ref
                                   │ pof_pipeline.joblib
                                   │ model_metadata.json
                                   ▼
        ┌──────────────────────────────────────────────┐
        │                model_utils.py                 │ <- single source of
        │   (feature schema · preprocessing · scoring)   │    truth, imported
        └───────┬─────────────────────┬──────────────────┘    by everything below
                │                     │
                ▼                     ▼
     ┌───────────────────┐   ┌──────────────────────┐
     │   api/main.py      │   │  dashboard/app.py     │
     │  FastAPI service   │◄──┤  Streamlit "Ops        │
     │  /score_trade      │   │  Control Room"        │
     │  /score_batch      │   │  KPIs · filters ·      │
     │  /health            │  │  SHAP drill-down       │
     └─────────┬───────────┘   └───────────▲───────────┘
               │ POST                      │ reads
               │                           │
     ┌─────────▼───────────────────────────┴───────────┐
     │       streaming/trade_simulator.py                │
     │  samples holdout trades → posts to API → logs     │
     │  results to streaming/live_scored_trades.csv       │
     └────────────────────────────────────────────────────┘
```

## 3. Project structure

```
settlement-pof-engine/
├── README.md
├── requirements.txt
├── data/
│   └── generate_synthetic_data.py   # synthetic trade + label generator
├── ml/
│   ├── model_utils.py               # schema / preprocessing / scoring (shared)
│   ├── train_model.py               # training, comparison, threshold selection
│   └── saved_model/                 # pof_pipeline.joblib, metadata, plots
├── api/
│   └── main.py                      # FastAPI scoring service
├── streaming/
│   └── trade_simulator.py           # simulates a live trade feed
├── dashboard/
│   └── app.py                       # Streamlit Operations Control Room
└── tests/
    └── test_pipeline.py
```

## 4. Setup

```bash
cd settlement-pof-engine
python3 -m venv venv

# macOS / Linux / WSL
source venv/bin/activate
# Windows (PowerShell)
# venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## 5. Running it, in order

Each script resolves its own paths relative to its file location, so you can
run these from anywhere — but the order matters the first time through.

```bash
# 1. Generate the synthetic dataset (~5s)
python data/generate_synthetic_data.py

# 2. Train, compare, calibrate and serialize the model (~4-5 min)
python ml/train_model.py

# 3. Start the scoring API (separate terminal, leave running)
uvicorn api.main:app --reload --port 8000

# 4. Stream simulated live trades against it (separate terminal)
python streaming/trade_simulator.py --num-trades 200 --interval 1.0
#    ...or rebuild the committed Streamlit Cloud snapshot without the API:
#    python streaming/trade_simulator.py --offline --reset-log --num-trades 300 --seed 7

# 5. Open the Operations Control Room (separate terminal)
streamlit run dashboard/app.py

# Anytime: run the test suite
pytest tests/ -v
```

`trade_simulator.py` accepts `--source synthetic` to generate fresh trades
on the fly instead of sampling the holdout set, `--interval` to change the
feed speed, and `--reset-log` to clear `streaming/live_scored_trades.csv`.

## 6. Results (this run)

Live demo: https://settlement-pof-engine-5qbt7nctlwewtmqhceoler.streamlit.app/
(the **Model card** tab shows every number below, read straight from
`ml/saved_model/model_metadata.json`).

### Evaluation design

| Period | Dates | Trades | Fail rate | Used for |
|---|---|---|---|---|
| Train | 2026-01-02 → 2026-03-31 (63 trading days) | 139,931 | 4.52% | fitting, `TimeSeriesSplit` CV for hyperparameters |
| Validation | 2026-04-01 → 2026-04-13 (9 days) | 19,905 | 4.34% | model selection, calibration fit |
| **Test** | **2026-04-14 → 2026-05-07 (18 days)** | **40,164** | **4.47%** | scored **once**, nothing tuned on it |

The split is **time-based by whole trading day**: every test trade happens
after every training trade. An earlier version of this project used a random
stratified split and also picked its threshold and model **on the test set**.
Both issues are fixed here.

### Headline metrics (test period)

| Metric | Value | Reference point |
|---|---|---|
| Base fail rate | **4.47%** (1,794 of 40,164) | |
| PR-AUC | **0.337** | random classifier = 0.045 → 7.5x lift |
| ROC-AUC | 0.835 | |
| Brier score (calibrated PoF) | **0.0350** | always predicting the base rate = 0.0427 (skill score 0.18) |
| Brier score (raw model output) | 0.1428 | worse than the base-rate forecast; see below |
| Mean predicted PoF | 4.38% | observed 4.47% |

**Calibration.** `scale_pos_weight` reweights training, so raw XGBoost scores
are inflated (mean 0.33 vs. a 4.5% true rate). The fix is Platt scaling on
the logit of the raw score, fit on the validation period. It is monotonic, so
ROC-AUC and PR-AUC are unchanged, and the output becomes a real probability.
See `ml/saved_model/reliability_plot.png`.

### Threshold from stated costs, not F2

| Assumption | Value | Basis (illustrative) |
|---|---|---|
| Cost of a missed fail | **$1,000** | CSDR-style penalty, funding cost on the failed leg, buy-in/re-booking work, client friction |
| Cost of a false alert | **$75** | ~30–45 min of a loaded ~$100–150/hr ops analyst |

With calibrated probabilities, expected cost is minimized by alerting when
`PoF × $1,000 > $75`, i.e. **threshold = 75 / (75 + 1,000) = 0.0698**. No
data is fit to pick it. Override with
`python ml/train_model.py --cost-missed-fail X --cost-false-alert Y`.

| Policy (test period) | Recall | Precision | Trades flagged | Fails missed | Expected cost / trade |
|---|---|---|---|---|---|
| **Cost-optimal, PoF ≥ 0.0698 (deployed)** | **61.2%** | **21.4%** | **5,142 (12.8%)** | **696** | **$24.88** |
| F2-max (previous rule, chosen on validation) | 62.4% | 19.9% | 5,610 (14.0%) | 675 | $25.19 |
| No model: review nothing | 0% | n/a | 0 | 1,794 | $44.67 |
| Review every trade | 100% | 4.5% | 40,164 | 0 | $71.65 |

Under these costs the model cuts expected cost per trade by 44% compared with
having no triage.

Because the threshold is analytic, a different cost ratio needs no retraining:

| Missed-fail : false-alert cost | Threshold | Recall | Precision | Share flagged |
|---|---|---|---|---|
| 5 : 1 | 0.167 | 45.8% | 36.1% | 5.7% |
| 10 : 1 | 0.091 | 56.4% | 25.8% | 9.8% |
| **13.3 : 1 (stated)** | **0.070** | **61.2%** | **21.4%** | **12.8%** |
| 20 : 1 | 0.048 | 70.0% | 15.7% | 19.9% |
| 50 : 1 | 0.020 | 86.8% | 8.5% | 45.4% |

Risk tiers: **HIGH** = PoF ≥ 0.5 (253 test trades, 66.8% of which actually
failed). **MEDIUM** = 0.0698 ≤ PoF < 0.5 (19.0% failed). **LOW** = below the
alert threshold (2.0% failed). HIGH and MEDIUM together form the alert queue.

### How the triage reduction is computed

```
triage_reduction = 1 − flagged / total
                 = 1 − 5,142 / 40,164 = 87.2%   (test period, threshold 0.0698)
```

So 87.2% of trades need no manual review, **while 696 of 1,794 fails (39%)
fall outside the queue**. Always quote this number next to recall: "flag
nothing" scores a 100% reduction. The figure previously quoted (89%) came
from the same formula on the old random-split holdout at the F2 threshold
(1 − 4,330 / 40,000 = 89.2%, recall 56.7%).

### Model comparison

| Model | Validation PR-AUC (selection) | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| **XGBoost + scale_pos_weight** (selected) | 0.306 | 0.337 | 0.835 |
| XGBoost + SMOTE | 0.310 | 0.342 | 0.836 |
| Random Forest + class_weight | 0.265 | 0.296 | 0.819 |

The two XGBoost variants fall within the 0.005 PR-AUC tie band **on
validation**, so selection breaks the tie toward the simpler technique
(class weighting, with no synthetic samples). The test column is reported
for transparency only and was not used to choose.

### Leakage audit

- The only post-settlement column is `Settled_On_Time` (the label), listed in
  `POST_SETTLEMENT_COLUMNS`. Training asserts it is not a feature, and so does
  a test. `Trade_ID` and `Counterparty_LEI` are also excluded.
- Every feature is known at execution time: instrument attributes, SSI status,
  location, notional, time to the SDA cutoff, and day of week.
- No feature is suspiciously strong on its own. The best single numeric
  feature, `Historical_Fail_Rate_30D`, has a univariate ROC-AUC of 0.64.
- **Caveat for real data:** `Historical_Fail_Rate_30D` is generated here from
  latent counterparty risk, so it cannot leak. In production it must be built
  as an *as-of* join: only trades whose settlement outcome was known before
  this trade's execution timestamp, and never the trade itself. Otherwise it
  leaks the label.

### Explainability

- **Global:** `ml/saved_model/feature_importance.png` and
  `shap_beeswarm.png` show mean |SHAP| on a test-period sample. Grouped by
  source field: `SSI_Status` 1.06, `Historical_Fail_Rate_30D` 0.48,
  `minutes_to_cutoff` 0.30, `Asset_Class` 0.15, `Cross_Border` 0.08,
  `Trade_Value_USD` 0.07, `Settlement_Location` 0.03, `day_of_week` 0.02
  (the noise control comes last, as it should). This matches the generator's
  weights.
- **Per trade:** the dashboard drill-down shows exact TreeSHAP contributions
  (XGBoost `pred_contribs`) for the selected trade.

### Drift check

`ml/saved_model/reference_profile.json` stores the training-period
distribution of every input (decile bins for numeric features, category
shares otherwise) and of the PoF score. The **Drift** tab computes the
Population Stability Index of the scored-trade log against it (< 0.10 OK,
0.10–0.25 WARN, ≥ 0.25 ALERT). The test period against training is below
0.03 on every feature, as expected for a stationary simulator. A
demo toggle injects a synthetic shift to show the check firing.

Note: `trade_simulator.py --source synthetic` draws a **new counterparty
population**, so its `Historical_Fail_Rate_30D` distribution genuinely
differs from training, and the drift check flags it (see
`test_psi_detects_new_counterparty_population`).

## 7. Design decisions worth knowing about

- **`Counterparty_LEI` is deliberately not a model feature.** One-hot-encoding
  ~150 counterparty IDs would let the model partially memorize
  per-counterparty base rates through an ID rather than behavior, and would
  be useless for any counterparty not seen in training (a real cold-start
  problem). `Historical_Fail_Rate_30D` already carries that signal in a form
  that generalizes.
- **One schema, defined once.** `ml/model_utils.py` is the only place the
  feature list, preprocessing pipeline, and PoF-scoring logic are defined.
  `api/main.py`, `dashboard/app.py`, and `streaming/trade_simulator.py` all
  import it rather than re-implementing pieces of it — the standard way this
  kind of project quietly breaks is training and serving drifting apart.
- **SMOTE via `imblearn.pipeline.Pipeline`, not manual `fit_resample`.** This
  guarantees the oversampling step only fires inside `.fit()` and is a no-op
  during `.predict()` — verified this directly before relying on it rather
  than assuming.
- **SMOTE, not SMOTENC, oversamples in one-hot space.** Plain SMOTE
  interpolates in the already-one-hot-encoded feature space, which can
  produce fractional values for categorical dummy columns — a known
  limitation. `SMOTENC` handles mixed categorical/numeric data natively and
  would be the more principled production choice; it's noted here rather
  than silently swapped in, since combining it with the shared
  `ColumnTransformer` would require ordinal- rather than one-hot-encoding
  categoricals ahead of resampling.
- **The two XGBoost variants share tuned hyperparameters.**
  `RandomizedSearchCV` runs once, against the class-weighted variant; the
  SMOTE variant reuses those hyperparameters rather than getting its own
  search. That's not a shortcut for its own sake — it isolates the
  comparison to the effect of the imbalance-handling *technique*, rather
  than reintroducing hyperparameter variance as a confound.
- **PoF is a calibrated probability.** Raw `scale_pos_weight` scores are
  passed through Platt scaling (fit on the validation period, parameters in
  `model_metadata.json`) in `model_utils.score_trades`. That is what makes the
  analytic cost threshold valid, and what lets the dashboard sum PoF into
  "expected fails in queue". SHAP explanations still use the raw model's
  log-odds. Calibration is monotonic, so no driver changes direction.
- **The live dashboard "auto-refreshes" via a blocking `time.sleep` +
  `st.rerun()`.** That's a known, dependency-free vanilla-Streamlit pattern.
  `requirements.txt` deliberately doesn't include `streamlit-autorefresh` or
  similar; a production dashboard would use a proper push mechanism instead.
- **`explain_trade()` uses XGBoost's native `pred_contribs`, not the `shap`
  package, at serving time.** `pred_contribs` computes exact TreeSHAP values
  inside `libxgboost` itself — same math, without importing `shap` into the
  request path. `shap` is still used offline in `train_model.py` for the
  global feature-importance plot, where computing it isn't latency-sensitive.

## 8. Limitations & possible extensions

- All data is synthetic and the fail-probability model is hand-built, not
  fit to real settlement data — treat the specific recall/precision numbers
  as characteristic of *this* simulated distribution, not a claim about
  real-world settlement prediction.
- Drift monitoring is a PSI snapshot check, not a scheduled job with alerting,
  and it does not track label drift or realized performance once outcomes
  arrive.
- The cost figures ($1,000 / $75) are stated assumptions, not measured. An ops
  team should replace them with their own numbers.
- No real regulatory-penalty integration: the dashboard's exposure estimate
  is illustrative; a production version would pull actual CSDR penalty rate
  tables per instrument type and settlement location.
- `SMOTENC` (see above) is still open, as is rolling-origin backtesting
  across several test windows instead of one.

## 9. Testing

```bash
pytest tests/ -v
```

Tests that need the trained model (`ml/saved_model/`) or the holdout set
(`data/holdout_test_set.csv`) skip with a clear message if
`ml/train_model.py` hasn't been run yet, so the suite stays runnable at any
stage of the pipeline. Coverage includes: synthetic data schema and null
checks, feature engineering, PoF score range validation, a recall regression
against the fixed-seed holdout set, SHAP-style explanation output, and the
live FastAPI service (health check, valid scoring, and 422 on invalid input)
via `TestClient` — no running server required — plus evaluation-integrity
checks: no post-settlement features, time-ordered split, holdout is the
latest period, threshold matches the stated costs, PoF is calibrated on the
holdout, the triage number reproduces, and the PSI drift check stays quiet
on unchanged data and fires on a shift.
