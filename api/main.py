"""
FastAPI real-time scoring service for the Settlement PoF Engine.

Run: uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.model_utils import (  # noqa: E402
    load_metadata, load_pipeline, payload_records_to_dataframe,
    risk_flag_for_score, score_trades,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pof-api")

ml_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading PoF model pipeline...")
    ml_state["pipeline"] = load_pipeline()
    try:
        ml_state["metadata"] = load_metadata()
    except FileNotFoundError:
        ml_state["metadata"] = {}
    logger.info("Model loaded. Selected model: %s", ml_state["metadata"].get("selected_model", "unknown"))
    yield
    ml_state.clear()


app = FastAPI(
    title="Settlement PoF Engine",
    description="Real-time Probability-of-Failure scoring for securities trades ahead of T+1 settlement.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    if request.url.path in ("/score_trade", "/score_batch"):
        logger.info("%s completed in %.2fms", request.url.path, elapsed_ms)
    return response


class TradePayload(BaseModel):
    trade_id: str
    counterparty_lei: str = Field(min_length=20, max_length=20)
    asset_class: Literal["Equity", "Sovereign_Bond", "Corporate_Debt", "ETF"]
    cross_border: bool
    execution_timestamp: datetime
    ssi_status: Literal["Verified", "Unverified", "Missing"]
    trade_value_usd: float = Field(gt=0, description="Trade notional in USD")
    settlement_location: Literal["DTCC", "Euroclear", "Clearstream", "CREST"]
    historical_fail_rate_30d: float = Field(ge=0.0, le=1.0)


class ScoreResponse(BaseModel):
    trade_id: str
    pof_score: float
    risk_flag: Literal["HIGH", "MEDIUM", "LOW"]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": "pipeline" in ml_state,
        "selected_model": ml_state.get("metadata", {}).get("selected_model"),
        "alert_threshold": ml_state.get("metadata", {}).get("alert_threshold"),
        "high_threshold": ml_state.get("metadata", {}).get("high_threshold"),
        "pof_is_calibrated": bool(ml_state.get("metadata", {}).get("calibration")),
    }


@app.post("/score_trade", response_model=ScoreResponse)
def score_trade(trade: TradePayload):
    df = payload_records_to_dataframe([trade.model_dump()])
    md = ml_state.get("metadata", {})
    pof_score = float(score_trades(df, ml_state["pipeline"], md)[0])
    return ScoreResponse(
        trade_id=trade.trade_id,
        pof_score=round(pof_score, 6),
        risk_flag=risk_flag_for_score(pof_score, md),
    )


@app.post("/score_batch", response_model=list[ScoreResponse])
def score_batch(trades: list[TradePayload]):
    records = [t.model_dump() for t in trades]
    df = payload_records_to_dataframe(records)
    md = ml_state.get("metadata", {})
    scores = score_trades(df, ml_state["pipeline"], md)
    return [
        ScoreResponse(trade_id=t.trade_id, pof_score=round(float(s), 6), risk_flag=risk_flag_for_score(float(s), md))
        for t, s in zip(trades, scores)
    ]
