"""Unit tests for TDB parsing and Phase 2 dataset merging (anti-leakage & integrity)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.etl.fetch_typhoon_list import expand_date_range, parse_land_warning_window
from src.etl.merge_dataset import (
    compute_lag1_disaster_memory,
    join_mayor_by_term,
    merge_datasets,
)


def test_parse_land_warning_window_and_expand() -> None:
    land_html = """
    <table>
      <tr><th>發布時間</th><td>海上 2024-07-22 23:30:00<br>陸上 2024-07-23 11:30:00</td></tr>
      <tr><th>解除時間</th><td>陸上 2024-07-26 08:30:00<br>海上 2024-07-26 08:30:00</td></tr>
    </table>
    """
    start, end = parse_land_warning_window(land_html)
    assert start == "2024-07-23 11:30:00"
    assert end == "2024-07-26 08:30:00"
    assert expand_date_range(start, end) == [
        "2024-07-23",
        "2024-07-24",
        "2024-07-25",
        "2024-07-26",
    ]

    sea_only_html = """
    <table>
      <tr><th>發布時間</th><td>海上 2023-05-29 20:30:00</td></tr>
      <tr><th>解除時間</th><td>海上 2023-05-31 17:30:00</td></tr>
    </table>
    """
    assert parse_land_warning_window(sea_only_html) == (None, None)


def test_compute_lag1_disaster_memory_prevents_current_typhoon_leakage() -> None:
    ty_df = pd.DataFrame(
        [
            {"typhoon_id": "202403", "typhoon_name": "凱米", "date": "2024-07-24"},
            {"typhoon_id": "202403", "typhoon_name": "凱米", "date": "2024-07-25"},
            {"typhoon_id": "202418", "typhoon_name": "山陀兒", "date": "2024-10-02"},
        ]
    )
    dis_df = pd.DataFrame(
        [
            {
                "typhoon_id": "202314",
                "typhoon_name": "小犬",
                "warning_end_date": "2023-10-06",
                "county": "臺南市",
                "casualties_total": "5",
                "agri_crop_loss_10m_twd": "1.2",
            },
            {
                "typhoon_id": "202403",
                "typhoon_name": "凱米",
                "warning_end_date": "2024-07-26",
                "county": "臺南市",
                "casualties_total": "30",
                "agri_crop_loss_10m_twd": "45.0",
            },
            {
                "typhoon_id": "202418",
                "typhoon_name": "山陀兒",
                "warning_end_date": "2024-10-04",
                "county": "臺南市",
                "casualties_total": "12",
                "agri_crop_loss_10m_twd": "18.5",
            },
        ]
    )

    lag1 = compute_lag1_disaster_memory(ty_df, dis_df).set_index(["typhoon_id", "county"])

    # Gaemi (202403) MUST see Koinu (202314) losses, NOT Gaemi's own 30 / 45.0
    assert lag1.loc[("202403", "臺南市"), "prev_typhoon_id"] == "202314"
    assert lag1.loc[("202403", "臺南市"), "prev_casualties"] == pytest.approx(5.0)
    assert lag1.loc[("202403", "臺南市"), "prev_agri_loss"] == pytest.approx(1.2)

    # Krathon (202418) MUST see Gaemi (202403) losses
    assert lag1.loc[("202418", "臺南市"), "prev_typhoon_id"] == "202403"
    assert lag1.loc[("202418", "臺南市"), "prev_casualties"] == pytest.approx(30.0)
    assert lag1.loc[("202418", "臺南市"), "prev_agri_loss"] == pytest.approx(45.0)


def test_join_mayor_by_term_handles_inauguration_boundary() -> None:
    base = pd.DataFrame(
        [
            {"date": "2022-12-24", "county": "臺南市"},
            {"date": "2022-12-25", "county": "臺南市"},
        ]
    )
    mayors = pd.DataFrame(
        [
            {
                "county": "臺南市",
                "election_year": "2018",
                "mayor_name": "首長甲",
                "mayor_party": "民主進步黨",
                "mayor_gender": "M",
                "birth_date": "1963-09-26",
                "term_start_date": "2018-12-25",
                "term_end_date": "2022-12-24",
                "term_total_years": "4.0",
                "is_acting": "0",
                "corp_donation_ratio": "25.0",
            },
            {
                "county": "臺南市",
                "election_year": "2022",
                "mayor_name": "首長甲",
                "mayor_party": "民主進步黨",
                "mayor_gender": "M",
                "birth_date": "1963-09-26",
                "term_start_date": "2022-12-25",
                "term_end_date": "2026-12-24",
                "term_total_years": "4.0",
                "is_acting": "0",
                "corp_donation_ratio": "31.5",
            },
        ]
    )
    joined = join_mayor_by_term(base, mayors)
    assert joined.loc[0, "election_year"] == "2018"
    assert joined.loc[0, "corp_donation_ratio"] == "25.0"
    assert joined.loc[1, "election_year"] == "2022"
    assert joined.loc[1, "corp_donation_ratio"] == "31.5"


def test_merge_datasets_end_to_end_with_prior_year_socioecon_and_neighbors() -> None:
    ty = pd.DataFrame(
        [
            {
                "typhoon_id": "202403",
                "typhoon_name": "凱米",
                "typhoon_name_en": "Gaemi",
                "date": "2024-07-25",
                "intensity": "強烈",
                "source": "CWA_TDB",
            }
        ]
    )
    wx = pd.DataFrame(
        [
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "avg_rain_mm": 250.0,
                "max_rain_mm": 374.5,
                "avg_wind_ms": 9.8,
                "max_gust_ms": 30.7,
                "n_rain_stations_valid": 45,
                "n_wind_stations_valid": 38,
                "n_gust_stations_valid": 38,
                "n_stations_queried": 46,
            },
            {
                "date": "2024-07-25",
                "county": "高雄市",
                "avg_rain_mm": 310.0,
                "max_rain_mm": 500.0,
                "avg_wind_ms": 11.2,
                "max_gust_ms": 32.0,
                "n_rain_stations_valid": 50,
                "n_wind_stations_valid": 40,
                "n_gust_stations_valid": 40,
                "n_stations_queried": 52,
            },
        ]
    )
    hol = pd.DataFrame(
        [
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "typhoon_name": "凱米",
                "is_holiday": 1,
                "raw_announcement": "今天停止上班、停止上課。",
                "needs_manual_review": 0,
            },
            {
                "date": "2024-07-25",
                "county": "高雄市",
                "typhoon_name": "凱米",
                "is_holiday": 1,
                "raw_announcement": "今天停止上班、停止上課。",
                "needs_manual_review": 0,
            },
        ]
    )
    cal = pd.DataFrame(
        [
            {
                "date": "2024-07-25",
                "is_weekend_or_holiday": 0,
                "day_of_week_zh": "四",
                "calendar_description": "",
            }
        ]
    )
    soc = pd.DataFrame(
        [
            {
                "year": "2023",
                "county": "臺南市",
                "dependency_ratio": "43.1",
                "social_increase_rate": "1.5",
                "unemployment_rate": "3.4",
                "service_sector_rate": "55.2",
                "college_edu_rate": "47.0",
            },
            {
                "year": "2024",  # Must NOT be picked for 2024 storm (must use prior year 2023!)
                "county": "臺南市",
                "dependency_ratio": "99.9",
                "social_increase_rate": "99.9",
                "unemployment_rate": "99.9",
                "service_sector_rate": "99.9",
                "college_edu_rate": "99.9",
            },
        ]
    )

    # 1) Multi-county merge: Tainan sees neighbor Kaohsiung holiday=1
    merged, audit = merge_datasets(
        typhoon_df=ty,
        weather_county_df=wx,
        holidays_df=hol,
        calendar_df=cal,
        counties=["臺南市", "高雄市"],
        socioecon_df=soc,
        neighbors_map={"臺南市": ["高雄市"], "高雄市": ["臺南市"]},
    )
    assert audit["primary_key_unique"] is True
    assert audit["total_rows"] == 2
    tn_row = merged[merged["county"] == "臺南市"].iloc[0]
    assert tn_row["dependency_ratio"] == pytest.approx(43.1)  # 2023, NOT 2024
    assert tn_row["neighbor_holiday_flag"] == pytest.approx(1.0)
    assert tn_row["is_weekend_or_holiday"] == 0

    # 2) Single-county MVP merge: neighbor_holiday_flag is NaN (not falsely 0)
    merged_mvp, _ = merge_datasets(
        typhoon_df=ty,
        weather_county_df=wx,
        holidays_df=hol,
        calendar_df=cal,
        counties=["臺南市"],
        neighbors_map={"臺南市": ["高雄市"]},
    )
    assert math.isnan(merged_mvp.iloc[0]["neighbor_holiday_flag"])
