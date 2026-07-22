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
                      │      train_model.py     │  3-way model comparison,
                      │          (ml/)          │  F2-optimal threshold,
                      └────────────┬────────────┘  SHAP feature importance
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

# 2. Train, compare, and serialize the model (~3 min on 1 core)
python ml/train_model.py

# 3. Start the scoring API (separate terminal, leave running)
uvicorn api.main:app --reload --port 8000

# 4. Stream simulated live trades against it (separate terminal)
python streaming/trade_simulator.py --num-trades 200 --interval 1.0

# 5. Open the Operations Control Room (separate terminal)
streamlit run dashboard/app.py

# Anytime: run the test suite
pytest tests/ -v
```

`trade_simulator.py` accepts `--source synthetic` to generate fresh trades
on the fly instead of sampling the holdout set, `--interval` to change the
feed speed, and `--reset-log` to clear `streaming/live_scored_trades.csv`.

## 6. Results (this run)

**Selected model: `xgboost_weighted`** (XGBoost with `scale_pos_weight`,
tuned via `RandomizedSearchCV`). Trained on 160,000 rows, evaluated on an
untouched 40,000-row holdout (4.49% fail rate in both):

| Metric | Value |
|---|---|
| Recall (fail class) | **56.7%** |
| Precision (fail class) | 23.5% |
| F1 | 0.333 |
| ROC-AUC | 0.833 |
| PR-AUC | 0.321 (vs. 0.045 for a random classifier — ~7x lift) |
| Decision threshold | 0.649 |

Confusion matrix at that threshold (`[[TN, FP], [FN, TP]]`):
`[[34892, 3311], [778, 1019]]` — of 1,797 true fails in the holdout set, 1,019
are caught.

### Model comparison

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **XGBoost + scale_pos_weight** (selected) | 0.567 | 0.235 | 0.333 | 0.833 | **0.321** |
| XGBoost + SMOTE | 0.582 | 0.227 | 0.327 | 0.834 | 0.321 |
| Random Forest + class_weight (baseline) | 0.530 | 0.230 | 0.321 | 0.814 | 0.277 |

The two XGBoost variants are statistically indistinguishable here (PR-AUC
0.3210 vs. 0.3210 — within noise). `train_model.py` treats candidates within
`0.005` PR-AUC of the best as tied and **breaks ties toward the simpler
technique** (class-weighting has no synthetic-sample-generation step and
nothing extra to explain to an auditor), which is why the weighted variant,
not SMOTE, is the one actually serialized. Both clearly beat the Random
Forest baseline.

### Why threshold 0.649, and not something more aggressive on recall?

`train_model.py` selects the threshold that maximizes **F2** (recall
weighted 4x precision in the harmonic mean), directly operationalizing "false
negatives are expensive, false positives are cheap." But recall can be pushed
much higher than that at a real cost — in **alert volume**, not just
precision:

| Threshold criterion | Recall | Precision | Trades flagged |
|---|---|---|---|
| F1 (balanced) | 41.0% | 36.0% | 5.1% of all trades |
| **F2 (selected)** | **56.7%** | **23.5%** | **10.8%** |
| F3 | 74.2% | 14.0% | 23.7% of all trades |
| Recall target ≈ 90% | 90.0% | 7.3% | 55.3% of all trades |

(All rows computed against the actual serialized `xgboost_weighted` pipeline.)

Pushing recall to ~90% would mean flagging roughly half of all trades as
"high-risk" — at that point the flag has stopped being a triage signal.
F2 was chosen as a defensible middle ground; `ml/saved_model/recall_threshold_curve.png`
shows the full curve so a different operating point is a config change, not
a retrain, if an ops team's alert-volume tolerance differs.

### Feature importance validates the business logic

`ml/saved_model/feature_importance.png` (mean |SHAP value|, top 15):

1. `SSI_Status` (Verified / Missing / Unverified combined) — dominant
2. `Historical_Fail_Rate_30D` — close second
3. `minutes_to_cutoff`
4. `Cross_Border`, `Asset_Class_ETF`
5. ... `day_of_week` ranks 10th of 15, correctly identified as near-noise —
   it was included specifically as a feature with **no true relationship**
   to the label, as a sanity check that the model isn't picking up spurious
   signal.

This matches the weights used to *generate* the synthetic labels
(`data/generate_synthetic_data.py`), which is the point: the model recovered
the actual data-generating logic instead of some other correlate.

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
- **`scale_pos_weight` probabilities are reweighted scores, not calibrated
  probabilities.** They're valid for ranking and thresholding (which is all
  this system does with them) but shouldn't be read as "there's a 65% chance
  this exact trade fails." A production version would add an isotonic or
  Platt calibration step on top before using `pof_score` in anything
  dollar-denominated.
- **The dashboard's "CSDR penalty exposure avoided" tile is illustrative.**
  It assumes a flat 0.5bp of trade value per HIGH-flagged trade and that
  every flagged trade is actually remediated — real CSDR penalty rates vary
  by instrument liquidity and accrue per business day late. It's there to
  show the shape of the KPI a real ops dashboard would want, not to produce
  an auditable number.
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
- No model monitoring / drift detection: a real deployment would track
  feature and prediction drift over time, not just the one-time holdout
  metric this project checks in `tests/test_pipeline.py`.
- No real regulatory-penalty integration: the dashboard's exposure estimate
  is illustrative; a production version would pull actual CSDR penalty rate
  tables per instrument type and settlement location.
- `SMOTENC` (see above) and probability calibration (Platt/isotonic) are the
  two most concrete "next steps" if this were headed to production rather
  than a portfolio demo.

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
via `TestClient` — no running server required.
