# ⚡ Settlement PoF Engine

**Predict which trades will fail settlement before they fail.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-EB5E28)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-100%25%20synthetic-8A2BE2)

Each trade gets a **Probability of Failure (PoF)** score at execution time, so
an operations team can work the riskiest trades **before** the T+1 settlement
cutoff instead of reading about them in tomorrow's break report.

> 🧪 **Portfolio / demo project.** Every trade, counterparty and LEI is
> synthetic (`data/generate_synthetic_data.py`). No real market or client data
> is used.

🔗 **Live demo:** https://settlement-pof-engine-5qbt7nctlwewtmqhceoler.streamlit.app/
(if it doesn't open, see [Troubleshooting](#-troubleshooting-streamlit-dashboard-wont-load))

---

## 📑 Contents

1. [The problem in 30 seconds](#-the-problem-in-30-seconds)
2. [Results at a glance](#-results-at-a-glance)
3. [How it works](#-how-it-works)
4. [Quick start](#-quick-start)
5. [Run the full pipeline](#-run-the-full-pipeline)
6. [Using the API](#-using-the-api)
7. [Deploy the dashboard on Streamlit Cloud](#-deploy-the-dashboard-on-streamlit-cloud)
8. [Troubleshooting: dashboard won't load](#-troubleshooting-streamlit-dashboard-wont-load)
9. [Git and GitHub commands](#-git-and-github-commands)
10. [Model details](#-model-details)
11. [Design decisions](#-design-decisions)
12. [Limitations](#-limitations)

---

## 🎯 The problem in 30 seconds

| | |
|---|---|
| **What changed** | On 28 May 2024 US equities and corporate bonds moved from **T+2 to T+1** settlement. The time available to fix a bad trade roughly halved. |
| **The deadline** | DTCC's same-day affirmation cutoff is **9:00 PM ET on trade date**. Miss it and there is little time left to fix a mismatch or a missing settlement instruction (SSI). |
| **The cost** | Failed trades cost money: EU **CSDR** cash penalties (since Feb 2022), funding costs, re-booking work, unhappy clients. |
| **The idea** | Missing a fail is expensive. Checking a trade costs an analyst a few minutes. So the model is tuned to **catch fails (recall)**, not to maximise overall accuracy. |

```mermaid
flowchart LR
    A[Trade executed] --> B{PoF model}
    B -->|PoF ≥ 0.50| H[🔴 HIGH<br/>fix now]
    B -->|0.07 ≤ PoF < 0.50| M[🟠 MEDIUM<br/>review queue]
    B -->|PoF < 0.07| L[🟢 LOW<br/>no action]
    H --> S[Settles on T+1 ✅]
    M --> S
    L --> S
```

---

## 📊 Results at a glance

All numbers are from the **test period** (18 trading days the model never saw
during training or tuning, 40,164 trades).

| Metric | Value | What it means |
|---|---|---|
| Fail rate | **4.47%** | 1,794 of 40,164 trades failed |
| Recall | **61.2%** | Share of real fails the model flags |
| Precision | **21.4%** | About 1 in 5 flagged trades really fails (random picking: 1 in 22) |
| Trades flagged | **12.8%** | 5,142 trades go to the review queue |
| No review needed | **87.2%** | ...but 696 fails (39%) are outside the queue |
| PR-AUC | **0.337** | 7.5× better than random (0.045) |
| ROC-AUC | **0.835** | |
| Cost per trade | **$24.88** vs **$44.67** with no model | **−44%** expected cost |

**Cost per trade, by policy** (lower is better):

```
Review every trade   ███████████████████████████████████  $71.65
No model             ██████████████████████               $44.67
F2-max threshold     ████████████▍                        $25.19
Cost-optimal (used)  ████████████▏                        $24.88  ✅
```

**Risk tiers (test period):**

| Tier | Rule | Trades that actually failed |
|---|---|---|
| 🔴 HIGH | PoF ≥ 0.50 | **66.8%** (253 trades) |
| 🟠 MEDIUM | 0.0698 ≤ PoF < 0.50 | **19.0%** |
| 🟢 LOW | PoF < 0.0698 | **2.0%** |

<p align="center">
  <img src="ml/saved_model/cost_curve.png" width="48%" alt="Expected cost versus threshold">
  <img src="ml/saved_model/reliability_plot.png" width="48%" alt="Calibration reliability plot">
</p>

---

## 🏗 How it works

```mermaid
flowchart TD
    G["📦 data/generate_synthetic_data.py<br/>200k synthetic trades"] -->|trades_dataset.csv| T["🧠 ml/train_model.py<br/>time split · 3 models · calibration<br/>cost threshold · SHAP · drift profile"]
    T -->|pof_pipeline.joblib<br/>model_metadata.json| U["🧩 ml/model_utils.py<br/>ONE place for features,<br/>preprocessing and scoring"]
    U --> API["🌐 api/main.py<br/>FastAPI: /health /score_trade /score_batch"]
    U --> D["📊 dashboard/app.py<br/>Streamlit Ops Control Room"]
    SIM["📡 streaming/trade_simulator.py<br/>replays trades as a live feed"] -->|POST| API
    SIM -->|writes| LOG[("streaming/live_scored_trades.csv")]
    LOG -->|reads| D
```

**Dashboard tabs**

| Tab | Shows |
|---|---|
| **Live triage** | KPIs, filterable trade table (coloured by risk), per-trade SHAP "why this score?" chart |
| **Model card** | Time split, metrics, calibration, cost threshold, sensitivity table |
| **Explainability** | Global feature importance + SHAP beeswarm |
| **Drift** | PSI per feature vs. the training period, with a "inject drift" demo toggle |

**Project layout**

```
settlement-pof-engine/
├── data/generate_synthetic_data.py   # creates synthetic trades + labels
├── ml/
│   ├── model_utils.py                # shared schema / preprocessing / scoring
│   ├── train_model.py                # training, comparison, threshold
│   └── saved_model/                  # model, metadata, plots (committed)
├── api/main.py                       # FastAPI scoring service
├── streaming/
│   ├── trade_simulator.py            # fake live trade feed
│   └── live_scored_trades.csv        # snapshot used by the cloud demo
├── dashboard/app.py                  # Streamlit dashboard
├── tests/test_pipeline.py            # pytest suite
└── requirements.txt
```

---

## 🚀 Quick start

The trained model and a sample of scored trades are already committed, so the
dashboard works **straight after cloning**, with no training needed.

```bash
# 1. Clone
git clone https://github.com/HARDIK-WEB-OSS/settlement-pof-engine.git
cd settlement-pof-engine

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows PowerShell: venv\Scripts\Activate.ps1

# 3. Install
pip install -r requirements.txt

# 4. Open the dashboard  →  http://localhost:8501
streamlit run dashboard/app.py
```

---

## 🔁 Run the full pipeline

Run these in order the first time. Steps 3–5 each need their **own terminal**.

| # | Step | Command | Time |
|---|---|---|---|
| 1 | Generate data | `python data/generate_synthetic_data.py` | ~5 s |
| 2 | Train model | `python ml/train_model.py` | ~4–5 min |
| 3 | Start API | `uvicorn api.main:app --reload --port 8000` | keep running |
| 4 | Stream trades | `python streaming/trade_simulator.py --num-trades 200 --interval 1.0` | ~3 min |
| 5 | Dashboard | `streamlit run dashboard/app.py` | keep running |
| ✔ | Tests | `pytest tests/ -v` | ~1 min |

In the dashboard sidebar, tick **Auto-refresh live feed** to watch trades
arrive while step 4 runs.

**Useful options**

```bash
# Use your own cost assumptions (threshold = false_alert / (false_alert + missed_fail))
python ml/train_model.py --cost-missed-fail 1000 --cost-false-alert 75

# Generate brand-new trades instead of replaying the holdout set
python streaming/trade_simulator.py --source synthetic

# Rebuild the dashboard snapshot WITHOUT running the API (used for Streamlit Cloud)
python streaming/trade_simulator.py --offline --reset-log --num-trades 300 --seed 7
```

| Simulator flag | Default | Purpose |
|---|---|---|
| `--api-url` | `http://localhost:8000` | Where the API runs |
| `--num-trades` | `200` | How many trades to send |
| `--interval` | `1.0` | Seconds between trades |
| `--source` | `holdout` | `holdout` (replay test data) or `synthetic` (new trades) |
| `--offline` | off | Score in-process, no API needed |
| `--reset-log` | off | Empty `live_scored_trades.csv` first |
| `--seed` | none | Reproducible sampling |

---

## 🌐 Using the API

Start it with `uvicorn api.main:app --port 8000`, then open
**http://localhost:8000/docs** for interactive Swagger docs.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Is the model loaded? Which thresholds? |
| `POST` | `/score_trade` | Score one trade |
| `POST` | `/score_batch` | Score a list of trades |

```bash
curl -X POST http://localhost:8000/score_trade \
  -H "Content-Type: application/json" \
  -d '{
    "trade_id": "T-0001",
    "counterparty_lei": "SYNTH000000000000001",
    "asset_class": "Corporate_Debt",
    "cross_border": true,
    "execution_timestamp": "2026-04-20T15:45:00",
    "ssi_status": "Missing",
    "trade_value_usd": 2500000,
    "settlement_location": "Euroclear",
    "historical_fail_rate_30d": 0.12
  }'
```

Response:

```json
{ "trade_id": "T-0001", "pof_score": 0.580947, "risk_flag": "HIGH" }
```

Allowed values: `asset_class` ∈ `Equity, Sovereign_Bond, Corporate_Debt, ETF` ·
`ssi_status` ∈ `Verified, Unverified, Missing` · `settlement_location` ∈
`DTCC, Euroclear, Clearstream, CREST` · `counterparty_lei` must be exactly 20
characters. Invalid input returns **HTTP 422**.

---

## ☁️ Deploy the dashboard on Streamlit Cloud

1. Push the repo to GitHub (see [Git commands](#-git-and-github-commands)).
2. Go to **https://share.streamlit.io** → **Create app** → **Deploy a public app from GitHub**.
3. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `HARDIK-WEB-OSS/settlement-pof-engine` |
   | Branch | `main` |
   | Main file path | `dashboard/app.py` |
   | Advanced settings → Python | **3.12** |

4. Click **Deploy**. The first build takes a few minutes.
5. After it's live: **⋮ → Settings → Sharing** → set to **"This app is public"**
   so visitors aren't asked to log in.

The cloud app never trains anything. It loads `ml/saved_model/pof_pipeline.joblib`
and reads `streaming/live_scored_trades.csv`, and **both must be committed**.

---

## 🛠 Troubleshooting: Streamlit dashboard won't load

**Checked on 2026-12-07:**

| Check | Result |
|---|---|
| Dashboard run locally (`streamlit` AppTest, all 4 tabs) | ✅ No errors, 300 trades and every KPI render |
| Fresh `pip install -r requirements.txt` in a new venv (what the cloud does) | ✅ Installs and runs. Only warning: scikit-learn 1.9.1 loading a model saved with 1.9.0 |
| Model, metadata, plots and snapshot CSV committed to `main` | ✅ Present |
| Live URL | ⚠️ Redirects to the **Streamlit login page** (`share.streamlit.io/-/auth/...`) |

So the code works. The problem is on the Streamlit Cloud side. Work down this list:

| Symptom | Cause | Fix |
|---|---|---|
| URL asks you to **sign in** | App is **private**, or was deleted / belongs to another account | Sign in at share.streamlit.io with the GitHub account that owns the repo. If the app is listed: **⋮ → Settings → Sharing → Public**. If it's not listed, redeploy it (section above). |
| "This app has gone to sleep" | No visits for a few days | Click **Yes, get this app back up!** and wait ~1 min |
| "Error installing requirements" | A package failed to install | **⋮ → Manage app → logs**. Check the failing line in `requirements.txt` (see note below) |
| `ModuleNotFoundError` | Package missing from `requirements.txt` | Add it, commit, push. The app redeploys automatically |
| `FileNotFoundError ... pof_pipeline.joblib` | Model not committed | `git add ml/saved_model && git commit -m "Add model" && git push` |
| Unpickling / `AttributeError` loading the model | Cloud installed newer scikit-learn / xgboost than the model was trained with | Pin versions (below) or retrain and commit the model |
| Page loads but "No scored trades yet" | `streaming/live_scored_trades.csv` not committed | Run the `--offline` simulator command and commit the CSV |
| Build stuck / odd behaviour after changes | Stale container | **⋮ → Reboot app** |

**Recommended: pin the versions the model was trained with.** The model file was
pickled with these versions. Pinning them stops a future library release from
breaking the cloud app:

```text
scikit-learn==1.9.0
xgboost==3.3.0
imbalanced-learn==0.14.2
pandas==3.0.3
numpy==2.4.6
streamlit==1.60.0
```

> **Note on `httpx2`:** `requirements.txt` lists `httpx2`. It installs fine,
> but the standard client used by FastAPI's `TestClient` is **`httpx`**, and
> only the tests need it, not the dashboard. Consider replacing it with `httpx>=0.27`.

---

## 🧰 Git and GitHub commands

**First-time setup (once per machine)**

```bash
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
```

**Clone and run**

```bash
git clone https://github.com/HARDIK-WEB-OSS/settlement-pof-engine.git
cd settlement-pof-engine
```

**Everyday workflow**

```bash
git status                    # what changed?
git diff                      # see the exact changes
git add README.md             # stage one file  (or: git add .  for everything)
git commit -m "Update README" # save a snapshot
git pull --rebase origin main # get others' changes first
git push origin main          # upload → Streamlit Cloud redeploys automatically
```

**Work on a branch and open a pull request**

```bash
git checkout -b feature/my-change     # new branch
# ...edit files...
git add .
git commit -m "Describe the change"
git push -u origin feature/my-change
gh pr create --fill                   # needs GitHub CLI: https://cli.github.com
```

**Update the cloud demo after retraining**

```bash
python ml/train_model.py
python streaming/trade_simulator.py --offline --reset-log --num-trades 300 --seed 7
git add ml/saved_model streaming/live_scored_trades.csv
git commit -m "Retrain model and refresh demo snapshot"
git push origin main
```

**Housekeeping and undo**

```bash
git log --oneline -10                 # recent history
git restore <file>                    # discard uncommitted edits to a file
git reset --soft HEAD~1               # undo last commit, keep the changes

# Remove Windows ":Zone.Identifier" files that were committed by accident
git rm --cached -- '*:Zone.Identifier'
echo '*:Zone.Identifier' >> .gitignore
git commit -am "Remove Zone.Identifier files"
```

**Starting a brand-new repo from this folder** (only if it isn't on GitHub yet)

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/settlement-pof-engine.git
git push -u origin main
```

---

## 🔬 Model details

<details>
<summary><b>Evaluation design: time-based split</b></summary>

| Period | Dates | Trades | Fail rate | Used for |
|---|---|---|---|---|
| Train | 2026-01-02 → 2026-03-31 (63 days) | 139,931 | 4.52% | Fitting, `TimeSeriesSplit` CV |
| Validation | 2026-04-01 → 2026-04-13 (9 days) | 19,905 | 4.34% | Model choice, calibration |
| **Test** | **2026-04-14 → 2026-05-07 (18 days)** | **40,164** | **4.47%** | Scored **once**, never tuned on |

Every test trade happens after every training trade, as in real life. (An
earlier version used a random split and picked the threshold on the test set.
Both issues are fixed.)
</details>

<details>
<summary><b>Model comparison</b></summary>

| Model | Validation PR-AUC (used to choose) | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| **XGBoost + scale_pos_weight** ✅ | 0.306 | 0.337 | 0.835 |
| XGBoost + SMOTE | 0.310 | 0.342 | 0.836 |
| Random Forest + class_weight | 0.265 | 0.296 | 0.819 |

The two XGBoost models are within the 0.005 tie band on validation, so the
simpler one (class weights, no synthetic samples) wins. Test scores are shown
only for transparency.
</details>

<details>
<summary><b>Calibration: why PoF is a real probability</b></summary>

`scale_pos_weight` inflates raw scores (mean 0.33 vs a 4.5% true fail rate).
**Platt scaling** on the logit, fit on validation, fixes this:

| | Brier score | Mean predicted |
|---|---|---|
| Raw model | 0.1428 (worse than guessing the average) | 33% |
| **Calibrated PoF** | **0.0350** | **4.38%** (observed 4.47%) |
| Always predict base rate | 0.0427 | 4.47% |

Calibration is monotonic, so ranking metrics (ROC/PR-AUC) don't change.
</details>

<details>
<summary><b>Threshold from costs, not guesswork</b></summary>

| Assumption | Value | Basis (illustrative) |
|---|---|---|
| Missed fail | **$1,000** | Penalty, funding, re-booking, client friction |
| False alert | **$75** | ~30–45 min of an ops analyst |

Alert when `PoF × $1,000 > $75` → **threshold = 75 / (75 + 1,000) = 0.0698**.
No data is fitted to choose it, so changing the costs needs no retraining:

| Missed : false-alert cost | Threshold | Recall | Precision | Flagged |
|---|---|---|---|---|
| 5 : 1 | 0.167 | 45.8% | 36.1% | 5.7% |
| 10 : 1 | 0.091 | 56.4% | 25.8% | 9.8% |
| **13.3 : 1 (used)** | **0.070** | **61.2%** | **21.4%** | **12.8%** |
| 20 : 1 | 0.048 | 70.0% | 15.7% | 19.9% |
| 50 : 1 | 0.020 | 86.8% | 8.5% | 45.4% |

Triage reduction = 1 − 5,142 / 40,164 = **87.2%**. Always quote it next to
recall: flagging nothing would score 100%.
</details>

<details>
<summary><b>Explainability (SHAP)</b></summary>

Mean |SHAP| by input field (test sample):

```
SSI_Status                ████████████████████████████  1.06
Historical_Fail_Rate_30D  █████████████                 0.48
minutes_to_cutoff         ████████                      0.30
Asset_Class               ████                          0.15
Cross_Border              ██                            0.08
Trade_Value_USD           ██                            0.07
Settlement_Location       █                             0.03
day_of_week (noise check) ▌                             0.02
```

`day_of_week` has no link to the label and correctly ranks last. The dashboard
also shows exact per-trade TreeSHAP values (XGBoost `pred_contribs`).

<img src="ml/saved_model/shap_beeswarm.png" width="70%" alt="SHAP beeswarm">
</details>

<details>
<summary><b>Leakage audit</b></summary>

- The only post-settlement column is the label `Settled_On_Time`. Training and a test both assert it isn't a feature. `Trade_ID` and `Counterparty_LEI` are excluded too.
- Every feature is known at execution time.
- No single feature is suspiciously strong (best univariate ROC-AUC: 0.64).
- ⚠️ **Real data:** `Historical_Fail_Rate_30D` must be an *as-of* join (only outcomes known before this trade). Otherwise it leaks the label.
</details>

<details>
<summary><b>Drift monitoring (PSI)</b></summary>

`ml/saved_model/reference_profile.json` stores the training distribution of
every input and of the score. The **Drift** tab computes the Population
Stability Index for the live log:

| PSI | Status |
|---|---|
| < 0.10 | 🟢 OK |
| 0.10 – 0.25 | 🟠 WARN |
| ≥ 0.25 | 🔴 ALERT |

Test vs train is < 0.03 on every feature. `--source synthetic` creates new
counterparties, so the check correctly flags `Historical_Fail_Rate_30D`.
</details>

---

## 🧭 Design decisions

| Decision | Why |
|---|---|
| **No `Counterparty_LEI` feature** | ~150 IDs would be memorised and are useless for new counterparties. `Historical_Fail_Rate_30D` carries the signal and generalises. |
| **One shared `model_utils.py`** | API, dashboard and simulator import the same schema and scoring, so training and serving can't drift apart. |
| **SMOTE inside `imblearn` Pipeline** | Oversampling runs only in `.fit()`, never at prediction. |
| **SMOTE, not SMOTENC** | Known limitation: SMOTE interpolates one-hot columns. SMOTENC is the better choice but needs ordinal encoding first. |
| **Shared hyperparameters for both XGBoost models** | Isolates the effect of the imbalance technique. |
| **Calibrated PoF** | Makes the cost threshold valid and lets the dashboard sum PoF into "expected fails". |
| **`time.sleep` + `st.rerun()` auto-refresh** | No extra dependency. Production would use push updates. |
| **`pred_contribs` instead of `shap` at serving time** | Same TreeSHAP maths, no heavy import in the request path. |

---

## ⚠️ Limitations

- Data and fail mechanics are **synthetic**. The numbers describe this simulation, not real markets.
- The $1,000 / $75 costs are **assumptions**. Replace them with your own.
- Drift is a snapshot PSI check, not scheduled monitoring, and it doesn't track realised performance.
- No real CSDR penalty tables. The exposure figures are illustrative.
- Open: SMOTENC and rolling-origin backtests over several test windows.

---

## ✅ Testing

```bash
pytest tests/ -v
```

20 tests cover data schema, feature engineering, score range, recall regression,
SHAP output, the FastAPI endpoints (via `TestClient`, no server needed),
evaluation integrity (no leakage, time-ordered split, cost threshold,
calibration, triage number) and PSI drift detection. Tests that need the
trained model or holdout data **skip with a message** if training hasn't run yet.
