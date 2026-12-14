"""Unit tests for Phase 1 configuration files and county/env utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config_loader import (
    compute_effective_rain_threshold,
    get_county_rain_threshold,
    get_cwa_api_key,
    get_wind_thresholds,
    load_county_neighbors,
    load_county_thresholds,
    load_data_schemas,
    load_pipeline_config,
)
from src.utils.county_normalizer import (
    CANONICAL_COUNTIES,
    is_valid_county,
    normalize_county,
)
from src.utils.http_client import build_retry_session


def test_canonical_counties_count() -> None:
    assert len(CANONICAL_COUNTIES) == 22
    assert len(set(CANONICAL_COUNTIES)) == 22


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("臺南市", "臺南市"),
        ("台南市", "臺南市"),
        ("台南", "臺南市"),
        ("臺南市政府", "臺南市"),
        ("台北市", "臺北市"),
        ("台中市", "臺中市"),
        ("台東縣", "臺東縣"),
        ("馬祖", "連江縣"),
        (" 嘉義縣 ", "嘉義縣"),
    ],
)
def test_normalize_county_valid(raw_name: str, expected: str) -> None:
    assert normalize_county(raw_name) == expected


@pytest.mark.parametrize("ambiguous_or_invalid", ["新竹", "嘉義", "台北縣", "未知市", ""])
def test_normalize_county_rejects_ambiguous_or_invalid(ambiguous_or_invalid: str) -> None:
    with pytest.raises(ValueError):
        normalize_county(ambiguous_or_invalid)
    assert not is_valid_county(ambiguous_or_invalid)


def test_county_thresholds_covers_all_22_counties_and_matches_formula() -> None:
    cfg = load_county_thresholds()
    counties = cfg["counties"]
    assert set(counties.keys()) == set(CANONICAL_COUNTIES)

    for county_name, entry in counties.items():
        computed = compute_effective_rain_threshold(
            plain_mm=entry["plain_mm"],
            mountain_mm=entry.get("mountain_mm"),
        )
        assert entry["effective_rain_threshold_mm"] == pytest.approx(computed), (
            f"Effective threshold mismatch for {county_name}"
        )
        assert computed > 0


def test_specific_statutory_thresholds_and_historical_override() -> None:
    wind = get_wind_thresholds()
    assert wind["avg_wind_7_ms"] == pytest.approx(13.9)
    assert wind["max_gust_10_ms"] == pytest.approx(24.5)

    # Nantou: mountain 200mm, plain 350mm -> 275mm (Chen 2024 p.57)
    assert get_county_rain_threshold("南投縣") == pytest.approx(275.0)
    # Tainan & Taipei: unified 350mm
    assert get_county_rain_threshold("台南市") == pytest.approx(350.0)
    assert get_county_rain_threshold("臺北市") == pytest.approx(350.0)

    # Keelung: 350mm before 2026-04-24 amendment, 200mm on/after 2026-04-24
    assert get_county_rain_threshold("基隆市", as_of_date="2024-10-31") == pytest.approx(350.0)
    assert get_county_rain_threshold("基隆市", as_of_date="2026-07-10") == pytest.approx(200.0)
    assert get_county_rain_threshold("基隆市") == pytest.approx(200.0)


def test_county_neighbors_integrity() -> None:
    cfg = load_county_neighbors()
    neighbors = cfg["neighbors"]
    assert set(neighbors.keys()) == set(CANONICAL_COUNTIES)

    for county, adj_list in neighbors.items():
        assert county not in adj_list, f"{county} should not list itself as neighbor"
        for adj in adj_list:
            assert adj in CANONICAL_COUNTIES, f"Invalid neighbor {adj!r} for {county}"

    circle_members = [c for members in cfg["living_circles"].values() for c in members]
    assert set(circle_members) == set(CANONICAL_COUNTIES)


def test_pipeline_and_schema_configs_load_cleanly() -> None:
    pipeline_cfg = load_pipeline_config()
    assert pipeline_cfg["project"]["primary_key"] == ["date", "county", "typhoon_name"]
    assert "臺南市" in pipeline_cfg["scope"]["mvp"]["counties"]
    assert "county" in pipeline_cfg["inference_interface"]["required_inputs"]

    schemas_cfg = load_data_schemas()
    expected_schemas = {
        "typhoon_land_warnings",
        "mayors_politics",
        "disaster_history",
        "county_socioecon",
        "dgpa_holidays",
    }
    assert expected_schemas.issubset(set(schemas_cfg["schemas"].keys()))


def test_get_cwa_api_key_rejects_placeholder_and_reads_valid_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CWA_API_KEY", raising=False)
    placeholder_env = tmp_path / ".env"
    placeholder_env.write_text("CWA_API_KEY=CWA-YOUR-AUTHORIZATION-CODE-HERE\n", encoding="utf-8")

    with pytest.raises(EnvironmentError):
        get_cwa_api_key(required=True, env_path=placeholder_env)
    assert get_cwa_api_key(required=False, env_path=placeholder_env) is None

    valid_env = tmp_path / ".env.valid"
    valid_env.write_text("CWA_API_KEY=CWA-TEST-TOKEN-12345\n", encoding="utf-8")
    assert get_cwa_api_key(required=True, env_path=valid_env) == "CWA-TEST-TOKEN-12345"


def test_build_retry_session_mounts_retry_adapters() -> None:
    session = build_retry_session(headers={"Referer": "https://example.test/"}, total_retries=4)
    assert session.headers["Referer"] == "https://example.test/"
    assert "Mozilla/5.0" in session.headers["User-Agent"]

    https_adapter = session.get_adapter("https://example.test/")
    http_adapter = session.get_adapter("http://example.test/")
    assert https_adapter.max_retries.total == 4
    assert http_adapter.max_retries.total == 4
    assert 429 in https_adapter.max_retries.status_forcelist
    assert 503 in https_adapter.max_retries.status_forcelist
