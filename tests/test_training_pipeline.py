"""Unit tests for Phase 3 training, Logistic Exp(B), regime splits, and XGBoost+SHAP.

Uses deterministic synthetic mock data strictly within unit tests.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.build_features import build_features
from src.models.train import train_models


def _make_mock_multi_county_dataset(n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    counties = ["臺南市", "臺北市", "南投縣", "高雄市"]
    dates = pd.date_range("2021-07-01", periods=n_rows, freq="12D")

    rows = []
    for i in range(n_rows):
        county = counties[i % len(counties)]
        is_kmt_party = "中國國民黨" if county in ("臺北市", "南投縣") else "民主進步黨"
        avg_rain = float(rng.gamma(shape=1.8, scale=85.0))
        max_rain = avg_rain * float(rng.uniform(1.2, 2.2))
        avg_wind = float(rng.gamma(shape=2.5, scale=3.5))
        max_gust = avg_wind * float(rng.uniform(1.8, 2.8))
        weekend = int(i % 4 == 0)
        prev_agri = float(rng.exponential(scale=12.0))

        # Ground-truth logit with strong weather + mild political signal
        z = (
            -4.2
            + 0.032 * (avg_rain / 3.5)
            + 0.025 * (avg_wind / 0.139)
            + 0.018 * (max_gust / 0.245)
            - 0.65 * (1.0 if is_kmt_party == "中國國民黨" else 0.0)
            + 0.02 * prev_agri
        )
        prob = 1.0 / (1.0 + np.exp(-z))
        label = int(rng.random() < prob)

        rows.append(
            {
                "date": dates[i].strftime("%Y-%m-%d"),
                "county": county,
                "typhoon_name": f"模擬颱風{i // 6}",
                "typhoon_id": f"2023{(i // 6) + 1:02d}",
                "is_holiday": label,
                "avg_rain_mm": round(avg_rain, 2),
                "max_rain_mm": round(max_rain, 2),
                "avg_wind_ms": round(avg_wind, 2),
                "max_gust_ms": round(max_gust, 2),
                "is_weekend_or_holiday": weekend,
                "mayor_name": f"首長_{county}",
                "mayor_party": is_kmt_party,
                "mayor_gender": "F" if county == "南投縣" else "M",
                "birth_date": "1968-05-15" if county == "南投縣" else "1965-03-10",
                "election_year": 2018 if dates[i].year <= 2022 else 2022,
                "term_start_date": "2018-12-25" if dates[i].year <= 2022 else "2022-12-25",
                "term_total_years": 4.0,
                "corp_donation_ratio": 35.0 if is_kmt_party == "中國國民黨" else 22.0,
                "prev_casualties": int(rng.integers(0, 20)),
                "prev_agri_loss": round(prev_agri, 2),
                "dependency_ratio": 42.0 + (i % 4) * 3.0,
                "social_increase_rate": 1.5 - (i % 4) * 0.8,
                "unemployment_rate": 3.4 + (i % 4) * 0.2,
                "service_sector_rate": 55.0 + (i % 4) * 4.0,
                "college_edu_rate": 45.0 + (i % 4) * 5.0,
            }
        )
    return build_features(pd.DataFrame(rows))


def test_train_models_end_to_end_outputs_weights_metrics_and_shap(tmp_path: Path) -> None:
    feat_df = _make_mock_multi_county_dataset(n_rows=120)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    figures_dir = tmp_path / "figures"

    metadata = train_models(
        feat_df,
        models_dir=models_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
    )

    assert metadata["n_samples"] == 120
    assert "avg_rain_ratio" in metadata["active_features"]
    assert "is_kmt" in metadata["active_features"]
    assert metadata["xgboost_cv"]["stratified_kfold"]["roc_auc"] > 0.70
    assert "typhoon_group_kfold" in metadata["xgboost_cv"]

    # Verify Logistic weight table & regime splits
    logit_tbl = pd.read_csv(reports_dir / "logistic_weights.csv")
    assert {"model1_weather_only", "model_full_available"}.issubset(set(logit_tbl["model"]))
    assert {"B", "SE", "p_value", "Exp_B"}.issubset(set(logit_tbl.columns))

    # Verify all model artifacts, reports, and SHAP figures exist and are non-empty
    for expected_file in (
        models_dir / "xgb_model.joblib",
        models_dir / "logistic_sklearn.joblib",
        models_dir / "model_metadata.json",
        models_dir / "feature_defaults.json",
        reports_dir / "feature_vif.csv",
        reports_dir / "shap_feature_importance.csv",
        figures_dir / "shap_importance_bar.png",
        figures_dir / "shap_summary_beeswarm.png",
        figures_dir / "weather_probability_curves.png",
    ):
        assert expected_file.exists() and expected_file.stat().st_size > 0, f"Missing {expected_file}"

    # Verify reloaded XGBoost pipeline produces valid probabilities
    xgb_pipe = joblib.load(models_dir / "xgb_model.joblib")
    sample_X = feat_df[metadata["active_features"]].head(5)
    probs = xgb_pipe.predict_proba(sample_X)[:, 1]
    assert len(probs) == 5
    assert np.all((probs >= 0.0) & (probs <= 1.0))
