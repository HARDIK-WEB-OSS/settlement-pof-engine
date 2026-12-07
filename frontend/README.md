# PoF Terminal (frontend)

Dark, keyboard-first triage terminal for the Settlement Probability-of-Failure Engine. Vite + React + TypeScript + Tailwind v4 + motion.

## Run locally

```bash
uvicorn api.main:app --port 8000
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api/*` to `http://localhost:8000` (override with `POF_API_URL`), so the API needs no CORS changes.

Add `?cutoff=HH:MM` to the URL to move the cutoff (ET), for example to see the last-15-minutes pulse.

## Data flow

| What | Source |
|---|---|
| PoF score, risk band | `POST /score_batch` on load, `POST /score_trade` for the live feed, `R` to rescore |
| Thresholds, model status, latency | `GET /health` every 15 s, `X-Process-Time-Ms` header |
| Trade fields, per-trade SHAP, model card | `public/data/snapshot.json`, built from `streaming/live_scored_trades.csv`, `ml/saved_model/model_metadata.json` and `ml.model_utils.explain_trade` |

Counterparty name, ISIN and currency do not exist in the data. They are generated deterministically for display, marked `demo` in the UI, and never sent to the model. Settle date is execution date + 1 business day.

Rebuild the snapshot after retraining or re-running the simulator:

```bash
npm run snapshot
```

## Keyboard

`1` `2` views · `j` `k` move · `Enter` open · `Esc` close · `/` search · `c` `e` `d` chase / escalate / dismiss · `u` undo · `g` `G` top / bottom · `r` rescore · `p` pause feed · `f` filters (narrow screens)

Triage state is kept in the browser's localStorage.

## Deploy (free)

The frontend is static. The FastAPI service has to be hosted separately on a free tier that can run XGBoost, such as Render (free web service) or Hugging Face Spaces.

Vercel (Hobby): import the repo, set the root directory to `frontend`, and replace `YOUR-POF-API-HOST` in `vercel.json` with the API host. The rewrite proxies `/api/*`, so the browser never makes a cross-origin call.

Netlify (free): base directory `frontend`, build `npm run build`, publish `dist`, and add a `public/_redirects` line `/api/*  https://YOUR-POF-API-HOST/:splat  200`.
