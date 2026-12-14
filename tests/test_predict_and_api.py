"""Unit tests for Phase 4 inference CLI and FastAPI Web UI endpoints."""

from __future__ import annotations

from pathlib import Path
import json

from fastapi.testclient import TestClient

from app.main import create_app
from src.models.predict import TyphoonDayOffPredictor
from src.models.train import train_models
from src.utils.config_loader import get_project_root
from tests.test_training_pipeline import _make_mock_multi_county_dataset


def _build_test_predictor(tmp_path: Path) -> TyphoonDayOffPredictor:
    feat_df = _make_mock_multi_county_dataset(n_rows=100)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    figures_dir = tmp_path / "figures"
    train_models(
        feat_df,
        models_dir=models_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
    )
    return TyphoonDayOffPredictor(models_dir=models_dir, reports_dir=reports_dir)


def test_predictor_required_only_and_optional_overrides(tmp_path: Path) -> None:
    pred = _build_test_predictor(tmp_path)

    # 1. Required inputs only -> optional fields auto-filled cleanly
    res_min = pred.predict(
        county="台南市",
        forecast_avg_rain_mm=180.0,
        forecast_avg_wind_ms=11.0,
        forecast_max_gust_ms=26.0,
    )
    assert res_min["county"] == "臺南市"
    assert 0.0 <= res_min["xgb_probability"] <= 1.0
    assert 0.0 <= res_min["logistic_probability"] <= 1.0
    assert len(res_min["top_3_factors"]) == 3
    assert res_min["statutory_summary"]["meets_any_legal_std"] is True  # 26.0 >= 24.5

    # 2. Full optional overrides respected and reflected in provenance
    res_full = pred.predict(
        county="臺北市",
        forecast_avg_rain_mm=40.0,
        forecast_avg_wind_ms=6.0,
        forecast_max_gust_ms=15.0,
        forecast_max_rain_mm=80.0,
        target_date="2026-08-15",
        mayor_party="中國國民黨",
        mayor_gender="M",
        mayor_age=48.0,
        tenure_ratio=100.0,
        corp_donation_ratio=42.2,
        is_weekend_or_holiday=1,
    )
    assert res_full["statutory_summary"]["meets_any_legal_std"] is False
    factor_map = {f["feature"]: f for f in res_full["all_factors"]}
    assert factor_map["is_kmt"]["value"] == 1.0
    assert "使用者輸入" in factor_map["is_kmt"]["source"]
    assert factor_map["corp_donation_ratio"]["value"] == 42.2


def test_fastapi_endpoints_predict_counties_and_insights(tmp_path: Path) -> None:
    pred = _build_test_predictor(tmp_path)
    app = create_app(predictor=pred)
    client = TestClient(app)

    # Index HTML served cleanly with security headers
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "台灣各縣市颱風假決策分析與預測系統" in r_idx.text
    assert r_idx.headers.get("x-content-type-options") == "nosniff"
    assert r_idx.headers.get("x-frame-options") == "DENY"
    assert r_idx.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

    # Health & Counties list
    assert client.get("/api/health").status_code == 200
    r_counties = client.get("/api/counties")
    assert r_counties.status_code == 200
    assert len(r_counties.json()["counties"]) == 22

    # County defaults
    r_def = client.get("/api/county-defaults/臺南市")
    assert r_def.status_code == 200
    assert r_def.json()["effective_rain_threshold_mm"] == 350.0

    # Predict with only 4 required fields
    r_pred = client.post(
        "/api/predict",
        json={
            "county": "南投縣",
            "forecast_avg_rain_mm": 280.0,
            "forecast_avg_wind_ms": 14.5,
            "forecast_max_gust_ms": 30.0,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["county"] == "南投縣"
    assert body["statutory_summary"]["effective_rain_threshold_mm"] == 275.0
    assert len(body["top_3_factors"]) == 3

    # Validation rejects negative rainfall
    r_bad = client.post(
        "/api/predict",
        json={
            "county": "臺南市",
            "forecast_avg_rain_mm": -10,
            "forecast_avg_wind_ms": 5,
            "forecast_max_gust_ms": 10,
        },
    )
    assert r_bad.status_code == 422

    # Insights endpoint returns SHAP weights, Logistic Exp(B), VIF & curves
    r_ins = client.get("/api/model-insights")
    assert r_ins.status_code == 200
    ins = r_ins.json()
    assert len(ins["shap_global_weights"]) > 0
    assert "model_full_available" in ins["logistic_weights_by_model"]
    assert "weather_curves_data" in ins

    # Historical typhoon list endpoint works cleanly
    r_typh = client.get("/api/typhoons")
    assert r_typh.status_code == 200
    assert "typhoons" in r_typh.json()
    assert client.get("/api/typhoons/UNKNOWN_9999").status_code == 404

    # GZip compression active for larger JSON payloads
    r_gzip = client.get("/api/model-insights", headers={"Accept-Encoding": "gzip"})
    assert r_gzip.status_code == 200
    assert r_gzip.headers.get("content-encoding") == "gzip"


def test_production_model_artifacts_meet_quality_gates() -> None:
    """Regression guard on real trained artifacts (when present on disk)."""
    meta_path = get_project_root() / "outputs" / "models" / "model_metadata.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["n_samples"] >= 1000
    assert len(meta["counties_trained"]) == 22

    grp = meta["xgboost_cv"]["typhoon_group_kfold"]
    assert grp["roc_auc"] >= 0.85
    assert grp["brier_score"] <= 0.13

    max_vif = max(float(v["vif"]) for v in meta["vif_table"] if v.get("vif") is not None)
    assert max_vif < 5.0
