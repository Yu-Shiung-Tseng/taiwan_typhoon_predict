"""Configuration and environment variable loading utilities."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values, load_dotenv

from src.utils.county_normalizer import normalize_county

_PLACEHOLDER_KEYS: frozenset[str] = frozenset(
    {
        "",
        "CWA-YOUR-AUTHORIZATION-CODE-HERE",
        "YOUR_API_KEY",
        "CHANGEME",
    }
)


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    # src/utils/config_loader.py -> parents[2] is project root
    return Path(__file__).resolve().parents[2]


def load_env(env_path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load environment variables from `.env` if present."""
    target = env_path if env_path is not None else get_project_root() / ".env"
    if target.exists():
        load_dotenv(dotenv_path=target, override=override)
        return target
    return None


def get_cwa_api_key(*, required: bool = True, env_path: Path | None = None) -> str | None:
    """Retrieve CWA_API_KEY from environment/.env without exposing placeholder values."""
    if env_path is not None:
        values = dotenv_values(env_path) if env_path.exists() else {}
        api_key = (values.get("CWA_API_KEY") or "").strip()
    else:
        load_env(env_path=None, override=False)
        api_key = os.getenv("CWA_API_KEY", "").strip()
    if api_key in _PLACEHOLDER_KEYS:
        if required:
            raise EnvironmentError(
                "CWA_API_KEY is not configured. Please copy `.env.example` to `.env` "
                "and set a valid authorization code from https://opendata.cwa.gov.tw/."
            )
        return None
    return api_key


def load_yaml_config(filename: str, *, configs_dir: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file from `configs/`."""
    base_dir = configs_dir if configs_dir is not None else get_project_root() / "configs"
    config_path = base_dir / filename
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {config_path}, got {type(data).__name__}")
    return data


def load_county_thresholds(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load `configs/county_thresholds.yaml`."""
    return load_yaml_config("county_thresholds.yaml", configs_dir=configs_dir)


def load_county_neighbors(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load `configs/county_neighbors.yaml`."""
    return load_yaml_config("county_neighbors.yaml", configs_dir=configs_dir)


def load_pipeline_config(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load `configs/pipeline_config.yaml`."""
    return load_yaml_config("pipeline_config.yaml", configs_dir=configs_dir)


def load_data_schemas(configs_dir: Path | None = None) -> dict[str, Any]:
    """Load `configs/data_schemas.yaml`."""
    return load_yaml_config("data_schemas.yaml", configs_dir=configs_dir)


def _parse_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def compute_effective_rain_threshold(
    plain_mm: float | int,
    mountain_mm: float | int | None = None,
) -> float:
    """Compute a county's unified rainfall threshold per Chen (2024) & project spec.

    If a county defines separate mountain and plain thresholds, take their arithmetic mean
    (e.g., Nantou: mountain 200mm, plain 350mm -> 275.0mm). Otherwise use the unified value.
    """
    plain = float(plain_mm)
    if plain <= 0:
        raise ValueError(f"plain_mm must be positive, got {plain_mm}")
    if mountain_mm is None:
        return plain
    mountain = float(mountain_mm)
    if mountain <= 0:
        raise ValueError(f"mountain_mm must be positive, got {mountain_mm}")
    return round((plain + mountain) / 2.0, 2)


def get_county_rain_threshold(
    county: str,
    *,
    as_of_date: str | date | datetime | None = None,
    thresholds_config: dict[str, Any] | None = None,
) -> float:
    """Return the effective 24h rainfall threshold (mm) for a county.

    If `as_of_date` is provided and the county has `historical_overrides`, applies the
    statutory threshold that was in effect on that date.
    """
    canonical = normalize_county(county)
    config = thresholds_config if thresholds_config is not None else load_county_thresholds()
    counties = config.get("counties", {})
    if canonical not in counties:
        raise KeyError(f"County {canonical!r} missing from county_thresholds.yaml")

    entry = counties[canonical]
    if as_of_date is not None and entry.get("historical_overrides"):
        target_date = _parse_date(as_of_date)
        for override in entry["historical_overrides"]:
            start = _parse_date(override["effective_from"]) if override.get("effective_from") else date.min
            end = _parse_date(override["effective_to"]) if override.get("effective_to") else date.max
            if start <= target_date <= end:
                return compute_effective_rain_threshold(
                    plain_mm=override["plain_mm"],
                    mountain_mm=override.get("mountain_mm"),
                )

    return compute_effective_rain_threshold(
        plain_mm=entry["plain_mm"],
        mountain_mm=entry.get("mountain_mm"),
    )


def get_wind_thresholds(thresholds_config: dict[str, Any] | None = None) -> dict[str, float]:
    """Return statutory wind speed thresholds (m/s) for average wind and max gust."""
    config = thresholds_config if thresholds_config is not None else load_county_thresholds()
    wind = config["wind_thresholds_ms"]
    return {
        "avg_wind_7_ms": float(wind["avg_wind_7_ms"]),
        "max_gust_10_ms": float(wind["max_gust_10_ms"]),
    }
