"""Unit tests for CODiS/CWA weather cleaning and multi-station county aggregation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.etl.fetch_cwa_weather import (
    aggregate_station_daily_to_county,
    classify_station_type,
    clean_codis_numeric,
    extract_daily_obs_from_codis_response,
)


@pytest.mark.parametrize(
    ("raw", "is_precip", "expected"),
    [
        (254.0, True, 254.0),
        (0, True, 0.0),
        (-9.8, True, 0.0),   # CODiS trace rain sentinel
        ("T", True, 0.0),    # String trace rain
        ("t", True, 0.0),
        (9.1, False, 9.1),
        ("24.7", False, 24.7),
    ],
)
def test_clean_codis_numeric_valid(raw: object, is_precip: bool, expected: float) -> None:
    assert clean_codis_numeric(raw, is_precipitation=is_precip) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("raw", "is_precip"),
    [
        (None, True),
        ("", True),
        ("X", True),
        ("/", False),
        ("-99", False),
        (-9.5, True),       # Precipitation faulty/missing sentinel
        (-99.7, False),     # Missing temperature/wind sentinel
        (-999.9, False),
        (-9999.7, False),
        (-9.8, False),      # Trace sentinel only valid for precipitation, not wind
    ],
)
def test_clean_codis_numeric_missing_returns_nan(raw: object, is_precip: bool) -> None:
    assert math.isnan(clean_codis_numeric(raw, is_precipitation=is_precip))


def test_classify_station_type() -> None:
    assert classify_station_type("cwb", "467410") == "cwb"
    assert classify_station_type("auto", "C0N010") == "auto_C0"
    assert classify_station_type("auto", "C1N001") == "auto_C1"
    assert classify_station_type("agr", "72N100") is None


def test_extract_daily_obs_and_c1_wind_safeguard() -> None:
    mock_resp = {
        "code": 200,
        "data": [
            {
                "dts": [
                    {
                        "DataDate": "2024-07-25T00:00:00",
                        "Precipitation": {"Accumulation": 374.5},
                        "WindSpeed": {"Mean": 0.0},      # Even if stray 0 appears on C1
                        "PeakGust": {"Maximum": 0.0},
                    },
                    {
                        "DataDate": "2024-07-26T00:00:00",
                        "Precipitation": {"Accumulation": -9.8},
                        "WindSpeed": {"Mean": None},
                        "PeakGust": {"Maximum": None},
                    },
                ]
            }
        ],
    }
    rows = extract_daily_obs_from_codis_response(
        mock_resp,
        station_id="C1N001",
        station_name="沙崙",
        station_type="auto_C1",
        county="臺南市",
        target_dates={"2024-07-25", "2024-07-26"},
    )
    assert len(rows) == 2
    assert rows[0]["rain_mm"] == pytest.approx(374.5)
    assert math.isnan(rows[0]["avg_wind_ms"])
    assert math.isnan(rows[0]["max_gust_ms"])
    assert rows[1]["rain_mm"] == pytest.approx(0.0)


def test_aggregate_station_daily_to_county_does_not_dilute_wind_with_rain_stations() -> None:
    mock_df = pd.DataFrame(
        [
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "station_id": "467410",
                "station_name": "臺南",
                "station_type": "cwb",
                "rain_mm": 250.0,
                "avg_wind_ms": 10.0,
                "max_gust_ms": 25.0,
            },
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "station_id": "C0N010",
                "station_name": "鯤鯓國小",
                "station_type": "auto_C0",
                "rain_mm": 130.0,
                "avg_wind_ms": 14.0,
                "max_gust_ms": 31.0,
            },
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "station_id": "C1N001",
                "station_name": "沙崙",
                "station_type": "auto_C1",
                "rain_mm": 370.0,
                "avg_wind_ms": 0.0,   # Safeguard must wipe C1 wind to NaN
                "max_gust_ms": 0.0,
            },
            {
                "date": "2024-07-25",
                "county": "臺南市",
                "station_id": "C0N099",
                "station_name": "故障站",
                "station_type": "auto_C0",
                "rain_mm": np.nan,
                "avg_wind_ms": np.nan,
                "max_gust_ms": np.nan,
            },
        ]
    )

    agg = aggregate_station_daily_to_county(mock_df)
    assert len(agg) == 1
    row = agg.iloc[0]

    # Rain averages across all 3 valid stations: (250 + 130 + 370) / 3 = 250.0
    assert row["avg_rain_mm"] == pytest.approx(250.0)
    assert row["max_rain_mm"] == pytest.approx(370.0)
    assert row["n_rain_stations_valid"] == 3

    # Wind averages ONLY across the 2 valid wind-capable stations: (10 + 14) / 2 = 12.0
    assert row["avg_wind_ms"] == pytest.approx(12.0)
    assert row["max_gust_ms"] == pytest.approx(31.0)
    assert row["n_wind_stations_valid"] == 2
    assert row["n_gust_stations_valid"] == 2
    assert row["n_stations_queried"] == 4


def test_aggregate_excludes_alpine_peak_wind_while_keeping_mountain_rain() -> None:
    mock_df = pd.DataFrame(
        [
            {
                "date": "2024-07-25",
                "county": "南投縣",
                "station_id": "C0H890",
                "station_name": "埔里",
                "station_type": "auto_C0",
                "altitude": 440.0,
                "rain_mm": 120.0,
                "avg_wind_ms": 6.0,
                "max_gust_ms": 16.0,
            },
            {
                "date": "2024-07-25",
                "county": "南投縣",
                "station_id": "467550",
                "station_name": "玉山",
                "station_type": "cwb",
                "altitude": 3844.8,
                "rain_mm": 280.0,
                "avg_wind_ms": 22.0,
                "max_gust_ms": 48.0,
            },
        ]
    )
    agg = aggregate_station_daily_to_county(mock_df, wind_max_altitude_m=500.0)
    row = agg.iloc[0]
    # Rain includes BOTH plain + mountain stations: (120 + 280) / 2 = 200
    assert row["avg_rain_mm"] == pytest.approx(200.0)
    assert row["max_rain_mm"] == pytest.approx(280.0)
    # Wind/gust excludes 3845m Yushan peak -> reflects inhabited Puli (440m)
    assert row["avg_wind_ms"] == pytest.approx(6.0)
    assert row["max_gust_ms"] == pytest.approx(16.0)
