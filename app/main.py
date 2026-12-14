"""Lightweight FastAPI Web App & REST API for Typhoon Day-Off Predictor.

Launch locally:
    uvicorn app.main:app --reload --port 8000
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.models.predict import TyphoonDayOffPredictor
from src.utils.config_loader import get_project_root, load_pipeline_config

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"


class PredictionRequest(BaseModel):
    """Prediction payload: 4 required core inputs + optional political/mayor overrides."""

    # Required fields
    county: str = Field(..., description="縣市名稱（22 縣市之一，如 臺南市）")
    forecast_avg_rain_mm: float = Field(..., ge=0.0, le=3000.0, description="預報 24 小時平均降雨量 (mm)")
    forecast_avg_wind_ms: float = Field(..., ge=0.0, le=100.0, description="預報平均風速 (m/s)")
    forecast_max_gust_ms: float = Field(..., ge=0.0, le=120.0, description="預報最大陣風 (m/s)")

    # Optional fields (leave null/omitted to auto-fill latest county profile or date-derived values)
    date: str | None = Field(default=None, description="預測日期 YYYY-MM-DD（預設今日）")
    forecast_max_rain_mm: float | None = Field(default=None, ge=0.0, le=3500.0, description="預報最大降雨量 (mm)")
    mayor_party: str | None = Field(default=None, description="首長政黨（選填）")
    mayor_gender: str | None = Field(default=None, description="首長性別 M/F（選填）")
    mayor_age: float | None = Field(default=None, ge=25.0, le=100.0, description="首長當下年齡（選填）")
    tenure_ratio: float | None = Field(default=None, ge=0.0, le=100.0, description="現任經歷比率 %（選填）")
    corp_donation_ratio: float | None = Field(default=None, ge=0.0, le=100.0, description="企業政治獻金比率 %（選填）")
    is_weekend_or_holiday: int | None = Field(default=None, ge=0, le=1, description="是否例假日 0/1（選填）")
    is_election_period: int | None = Field(default=None, ge=0, le=1, description="是否選舉年或前一年 0/1（選填）")
    days_to_election: int | None = Field(default=None, ge=0, le=2000, description="距下次縣市長選舉天數（選填）")


def create_app(*, predictor: TyphoonDayOffPredictor | None = None) -> FastAPI:
    state: dict[str, Any] = {"predictor": predictor}
    predictor_lock = threading.Lock()

    def _get_predictor() -> TyphoonDayOffPredictor:
        if state["predictor"] is None:
            with predictor_lock:
                if state["predictor"] is None:
                    state["predictor"] = TyphoonDayOffPredictor()
        return state["predictor"]

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Pre-warm model singleton and historical replay cache at server startup
        # so the first user request incurs zero cold-start latency.
        try:
            pred = _get_predictor()
            pred._load_history_df()
        except FileNotFoundError:
            pass
        yield

    app = FastAPI(
        title="台灣各縣市颱風假決策分析與預測系統",
        description="輸入縣市與預報風雨（必填）及首長／政黨背景（選填），即時輸出放假機率與 SHAP 關鍵因子權重拆解。",
        version="0.2.0",
        lifespan=_lifespan,
    )

    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    root = get_project_root()
    cfg = load_pipeline_config()
    figures_dir = root / cfg["paths"]["outputs_figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    app.mount("/figures", StaticFiles(directory=str(figures_dir)), name="figures")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(
            index_file,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        pred = _get_predictor()
        return {
            "status": "ok",
            "n_samples": pred.metadata["n_samples"],
            "active_features": pred.active_features,
        }

    @app.get("/api/counties")
    def list_counties() -> dict[str, Any]:
        pred = _get_predictor()
        return {"counties": pred.list_all_county_profiles()}

    @app.get("/api/county-defaults/{county}")
    def get_county_defaults(county: str) -> dict[str, Any]:
        pred = _get_predictor()
        try:
            return pred.get_county_profile(county)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/predict")
    def predict_dayoff(req: PredictionRequest) -> dict[str, Any]:
        pred = _get_predictor()
        try:
            return pred.predict(
                county=req.county,
                forecast_avg_rain_mm=req.forecast_avg_rain_mm,
                forecast_avg_wind_ms=req.forecast_avg_wind_ms,
                forecast_max_gust_ms=req.forecast_max_gust_ms,
                target_date=req.date,
                forecast_max_rain_mm=req.forecast_max_rain_mm,
                mayor_party=req.mayor_party,
                mayor_gender=req.mayor_gender,
                mayor_age=req.mayor_age,
                tenure_ratio=req.tenure_ratio,
                corp_donation_ratio=req.corp_donation_ratio,
                is_weekend_or_holiday=req.is_weekend_or_holiday,
                is_election_period=req.is_election_period,
                days_to_election=req.days_to_election,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/model-insights")
    def model_insights() -> dict[str, Any]:
        pred = _get_predictor()
        return pred.get_model_insights()

    @app.get("/api/typhoons")
    def list_typhoons() -> dict[str, Any]:
        pred = _get_predictor()
        return {"typhoons": pred.list_historical_typhoons()}

    @app.get("/api/typhoons/{typhoon_id}")
    def get_typhoon_replay(typhoon_id: str, obs_date: str | None = None) -> dict[str, Any]:
        pred = _get_predictor()
        try:
            return pred.get_typhoon_replay(typhoon_id, obs_date=obs_date)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
