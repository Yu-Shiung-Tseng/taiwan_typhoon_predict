"""Unit tests for Phase 3 feature engineering (statutory ratios, politics, election cycle)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.build_features import (
    build_features,
    build_weather_ratios_for_record,
    compute_election_features,
    compute_mayor_age,
    compute_tenure_ratio,
    summarize_feature_availability,
)


def test_weather_ratios_match_chen_2024_formulas_and_legal_overrides() -> None:
    # Chen (2024 p. 56-57): wind 28.5 m/s / 13.9 * 100 = 205.0; Nantou rain std = 275mm
    res = build_weather_ratios_for_record(
        county="南投縣",
        avg_rain_mm=137.5,
        max_rain_mm=275.0,
        avg_wind_ms=28.5,
        max_gust_ms=24.5,
        as_of_date="2024-07-25",
    )
    assert res["effective_rain_threshold_mm"] == pytest.approx(275.0)
    assert res["avg_rain_ratio"] == pytest.approx(50.0)
    assert res["max_rain_ratio"] == pytest.approx(100.0)
    assert res["avg_wind_ratio"] == pytest.approx(205.036, abs=0.01)
    assert res["max_gust_ratio"] == pytest.approx(100.0)
    assert res["meets_any_legal_std"] == 1.0

    # Below legal standard even if max_rain >= 100% (Chen 2024 p. 66 uses avg_rain, avg_wind, max_gust)
    below = build_weather_ratios_for_record(
        county="臺南市",
        avg_rain_mm=100.0,
        max_rain_mm=400.0,
        avg_wind_ms=10.0,
        max_gust_ms=20.0,
        as_of_date="2024-07-25",
    )
    assert below["max_rain_ratio"] > 100.0
    assert below["meets_any_legal_std"] == 0.0

    # Keelung historical amendment override (350mm before 2026-04-24 vs 200mm on/after)
    kl_2024 = build_weather_ratios_for_record(
        county="基隆市", avg_rain_mm=200.0, max_rain_mm=200.0, avg_wind_ms=5.0, max_gust_ms=10.0, as_of_date="2024-10-31"
    )
    kl_2026 = build_weather_ratios_for_record(
        county="基隆市", avg_rain_mm=200.0, max_rain_mm=200.0, avg_wind_ms=5.0, max_gust_ms=10.0, as_of_date="2026-07-10"
    )
    assert kl_2024["avg_rain_ratio"] == pytest.approx(200.0 / 350.0 * 100.0, abs=0.01)
    assert kl_2026["avg_rain_ratio"] == pytest.approx(100.0)


def test_election_features_and_tenure_ratio_match_chen_2024() -> None:
    elections = {2018: "2018-11-24", 2022: "2022-11-26", 2026: "2026-11-28"}

    # 2021 (year before 2022 election) & 2022 (election year) -> 1; 2023/2024 -> 0; 2025 -> 1
    assert compute_election_features("2021-09-12", elections)[0] == 1
    is_elec, days = compute_election_features("2022-10-26", elections)
    assert is_elec == 1
    assert days == 31
    assert compute_election_features("2023-09-03", elections)[0] == 0
    assert compute_election_features("2024-07-25", elections)[0] == 0
    assert compute_election_features("2025-07-06", elections)[0] == 1

    # Chen (2024 Table 2): elected 2014 (4yr term) -> 2015=25.0, 2016=50.0, 2018=100.0
    assert compute_tenure_ratio("2015-08-08", election_year=2014, term_start_date="2014-12-25", term_total_years=4.0) == pytest.approx(25.0)
    assert compute_tenure_ratio("2016-09-14", election_year=2014, term_start_date="2014-12-25", term_total_years=4.0) == pytest.approx(50.0)
    assert compute_tenure_ratio("2018-07-11", election_year=2014, term_start_date="2014-12-25", term_total_years=4.0) == pytest.approx(100.0)

    assert compute_mayor_age("2024-07-25", "1963-09-26") == pytest.approx(60.83, abs=0.05)


def test_build_features_and_availability_excludes_missing_or_constant_columns() -> None:
    mock_merged = pd.DataFrame(
        [
            {
                "date": "2023-09-03",
                "county": "臺南市",
                "typhoon_name": "海葵",
                "typhoon_id": "202311",
                "is_holiday": 1,
                "avg_rain_mm": 80.0,
                "max_rain_mm": 150.0,
                "avg_wind_ms": 8.0,
                "max_gust_ms": 26.0,
                "is_weekend_or_holiday": 1,
                "mayor_party": "民主進步黨",
                "mayor_gender": "M",
                "birth_date": "1963-09-26",
                "election_year": 2022,
                "term_start_date": "2022-12-25",
                "term_total_years": 4.0,
                "corp_donation_ratio": float("nan"),
            },
            {
                "date": "2024-07-25",
                "county": "臺北市",
                "typhoon_name": "凱米",
                "typhoon_id": "202403",
                "is_holiday": 1,
                "avg_rain_mm": 199.5,
                "max_rain_mm": 350.0,
                "avg_wind_ms": 12.0,
                "max_gust_ms": 29.0,
                "is_weekend_or_holiday": 0,
                "mayor_party": "中國國民黨",
                "mayor_gender": "M",
                "birth_date": "1978-12-26",
                "election_year": 2022,
                "term_start_date": "2022-12-25",
                "term_total_years": 4.0,
                "corp_donation_ratio": float("nan"),
            },
        ]
    )
    feat_df = build_features(mock_merged)
    assert feat_df.loc[0, "is_kmt"] == 0.0
    assert feat_df.loc[1, "is_kmt"] == 1.0
    assert feat_df.loc[1, "avg_rain_ratio"] == pytest.approx(57.0)

    usable, details = summarize_feature_availability(feat_df)
    assert "avg_rain_ratio" in usable
    assert "is_kmt" in usable
    # Constant M across both rows -> excluded for zero variance
    assert details["mayor_gender_female"]["reason"] == "zero_variance"
    # All NaN -> excluded as pending static data
    assert details["corp_donation_ratio"]["reason"] == "all_missing_static_data_pending"
