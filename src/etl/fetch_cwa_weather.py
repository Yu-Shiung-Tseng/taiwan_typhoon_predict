"""Fetch and aggregate multi-station CWA / CODiS meteorological observations.

Aggregates ALL active stations within each target county across three official
categories per Chen (2024) & project spec:
  1. Surface manned stations (局屬地面氣象站, CODiS `cwb`, ID `46xxxx`)
  2. Automatic weather stations (自動氣象站, CODiS `auto_C0`, ID `C0xxxx`)
  3. Automatic rain stations (自動雨量站, CODiS `auto_C1`, ID `C1xxxx`)

Crucial domain safeguards:
  - Rain stations (`auto_C1`) do NOT measure wind; their wind/gust values remain
    NaN and are NEVER imputed as 0 when computing county average wind speed.
  - CODiS special sentinel codes are decoded accurately: `-9.8` (trace rain 'T')
    -> 0.0 mm; all other negative sentinel codes (`-9.5`, `-99.5`, `-99.7`,
    `-999.9`, `-9999.7`, etc.) -> NaN.
  - Also includes a secure CWA OpenData REST API client (`CWAOpenDataClient`)
    reading `CWA_API_KEY` strictly from `.env` for live/recent observations and
    typhoon alerts.
"""

from __future__ import annotations

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import sys
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.utils.config_loader import (
    get_cwa_api_key,
    get_project_root,
    load_env,
    load_pipeline_config,
)
from src.utils.county_normalizer import get_all_counties, normalize_county
from src.utils.http_client import build_retry_session

logger = logging.getLogger(__name__)

CODIS_STATION_LIST_URL = "https://codis.cwa.gov.tw/api/station_list"
CODIS_STATION_DATA_URL = "https://codis.cwa.gov.tw/api/station"
CODIS_REFERER_URL = "https://codis.cwa.gov.tw/StationData"
CWA_OPENDATA_BASE_URL = "https://opendata.cwa.gov.tw/api/v1/rest/datastore"

# CODiS Precipitation trace sentinel value (-9.8 -> "T" -> 0.0 mm)
_CODIS_TRACE_SENTINEL = -9.8
_MISSING_STR_TOKENS: frozenset[str] = frozenset(
    {"", "-", "--", "---", "/", "X", "V", "&", "...", "-99", "-99.0", "-999", "-999.0"}
)


def clean_codis_numeric(value: Any, *, is_precipitation: bool = False) -> float:
    """Decode a CODiS observation field into a valid non-negative float or NaN."""
    if value is None:
        return float("nan")
    if isinstance(value, str):
        text = value.strip()
        if is_precipitation and text.upper() == "T":
            return 0.0
        if text in _MISSING_STR_TOKENS:
            return float("nan")
        try:
            num = float(text)
        except ValueError:
            return float("nan")
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return float("nan")

    if np.isnan(num):
        return float("nan")

    if is_precipitation and abs(num - _CODIS_TRACE_SENTINEL) < 1e-6:
        return 0.0

    # CODiS encodes missing/faulty/masked observations using negative sentinels
    # (-9.5, -9.6, -9.7, -99.5, -99.7, -999.9, -9999.7, etc.)
    if num < 0.0:
        return float("nan")

    return num


def classify_station_type(station_attribute: str, station_id: str) -> str | None:
    """Map CODiS station group + stationID prefix into one of the 3 target classes.

    Returns 'cwb', 'auto_C0', 'auto_C1', or None (for non-target stations like 'agr').
    """
    attr = station_attribute.strip().lower()
    sid = station_id.strip().upper()
    if attr == "cwb":
        return "cwb"
    if attr == "auto":
        if sid.startswith("C0"):
            return "auto_C0"
        if sid.startswith("C1"):
            return "auto_C1"
    return None


def _build_codis_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Referer": CODIS_REFERER_URL,
        }
    )
    return session


def fetch_codis_station_catalog(
    *,
    raw_dir: Path | None = None,
    use_cache: bool = True,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch and normalize the CODiS station catalog for all 3 target station classes."""
    root = get_project_root()
    cache_dir = raw_dir if raw_dir is not None else root / "data" / "raw" / "cwa_weather"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "codis_station_list.json"

    if use_cache and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        session = _build_codis_session()
        resp = session.get(CODIS_STATION_LIST_URL, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    records: list[dict[str, Any]] = []
    for group in payload.get("data", []):
        attr = str(group.get("stationAttribute", ""))
        for item in group.get("item", []):
            sid = str(item.get("stationID", "")).strip()
            stn_type = classify_station_type(attr, sid)
            if stn_type is None:
                continue

            # Note: CODiS API spells the county field as `countryName`
            raw_county = str(item.get("countryName") or item.get("countyName") or "").strip()
            if not raw_county:
                continue
            try:
                county = normalize_county(raw_county, allow_short_name=False)
            except ValueError:
                continue

            start_date = str(item.get("stationStartDate") or "1900-01-01").strip()[:10]
            end_date_raw = str(item.get("stationEndDate") or "").strip()[:10]
            end_date = end_date_raw if end_date_raw else "9999-12-31"

            records.append(
                {
                    "station_id": sid,
                    "station_name": str(item.get("stationName", "")).strip(),
                    "station_type": stn_type,
                    "county": county,
                    "altitude": item.get("altitude"),
                    "longitude": item.get("longitude"),
                    "latitude": item.get("latitude"),
                    "start_date": start_date,
                    "end_date": end_date,
                }
            )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(subset=["station_id", "station_type"]).reset_index(drop=True)
    return df


def extract_daily_obs_from_codis_response(
    response_json: dict[str, Any],
    *,
    station_id: str,
    station_name: str,
    station_type: str,
    county: str,
    target_dates: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse a CODiS `report_month` JSON payload into clean station-day records."""
    data_list = response_json.get("data") or []
    if not data_list or not isinstance(data_list, list):
        return []

    dts = data_list[0].get("dts") or []
    rows: list[dict[str, Any]] = []
    has_wind_sensor = station_type in ("cwb", "auto_C0")

    for rec in dts:
        data_date = str(rec.get("DataDate", ""))[:10]
        if not data_date:
            continue
        if target_dates is not None and data_date not in target_dates:
            continue

        precip_obj = rec.get("Precipitation") or {}
        wind_obj = rec.get("WindSpeed") or {}
        gust_obj = rec.get("PeakGust") or {}

        rain_mm = clean_codis_numeric(precip_obj.get("Accumulation"), is_precipitation=True)
        if has_wind_sensor:
            avg_wind_ms = clean_codis_numeric(wind_obj.get("Mean"), is_precipitation=False)
            max_gust_ms = clean_codis_numeric(gust_obj.get("Maximum"), is_precipitation=False)
        else:
            # Auto rain stations (C1) have no anemometer; strictly NaN, never 0.0
            avg_wind_ms = float("nan")
            max_gust_ms = float("nan")

        rows.append(
            {
                "date": data_date,
                "county": county,
                "station_id": station_id,
                "station_name": station_name,
                "station_type": station_type,
                "rain_mm": rain_mm,
                "avg_wind_ms": avg_wind_ms,
                "max_gust_ms": max_gust_ms,
            }
        )
    return rows


def aggregate_station_daily_to_county(
    station_daily_df: pd.DataFrame,
    *,
    wind_max_altitude_m: float | None = 500.0,
) -> pd.DataFrame:
    """Aggregate multi-station daily observations to county-day level.

    Per Chen (2024) & project spec (with alpine wind outlier safeguard):
      - `avg_rain_mm`: arithmetic mean of valid rain readings across all 3 station types
      - `max_rain_mm`: maximum valid rain reading across all 3 station types
      - `avg_wind_ms`: arithmetic mean of valid mean wind speeds across inhabited lowland
        wind-capable stations (`altitude < wind_max_altitude_m`, excluding unmanned alpine
        peaks such as Yushan 3860m / Hehuanshan 3402m; falls back to all wind stations if
        a county has no lowland stations on that date)
      - `max_gust_ms`: maximum valid peak gust across inhabited lowland wind-capable stations
    """
    expected_cols = [
        "date",
        "county",
        "avg_rain_mm",
        "max_rain_mm",
        "avg_wind_ms",
        "max_gust_ms",
        "n_rain_stations_valid",
        "n_wind_stations_valid",
        "n_gust_stations_valid",
        "n_stations_queried",
    ]
    if station_daily_df.empty:
        return pd.DataFrame(columns=expected_cols)

    df = station_daily_df.copy()
    # Enforce safeguard: auto_C1 wind & gust must always be NaN
    c1_mask = df["station_type"] == "auto_C1"
    df.loc[c1_mask, ["avg_wind_ms", "max_gust_ms"]] = np.nan

    has_alt = "altitude" in df.columns
    if has_alt:
        df["altitude"] = pd.to_numeric(df["altitude"], errors="coerce")

    grouped_rows: list[dict[str, Any]] = []
    for (obs_date, county), grp in df.groupby(["date", "county"], sort=True):
        rain_valid = grp["rain_mm"].dropna()

        # Filter alpine summit anemometers from wind/gust while keeping all rain stations
        if has_alt and wind_max_altitude_m is not None:
            low_grp = grp[grp["altitude"].isna() | (grp["altitude"] < float(wind_max_altitude_m))]
            wind_valid = low_grp["avg_wind_ms"].dropna()
            gust_valid = low_grp["max_gust_ms"].dropna()
            if len(wind_valid) == 0:
                wind_valid = grp["avg_wind_ms"].dropna()
            if len(gust_valid) == 0:
                gust_valid = grp["max_gust_ms"].dropna()
        else:
            wind_valid = grp["avg_wind_ms"].dropna()
            gust_valid = grp["max_gust_ms"].dropna()

        grouped_rows.append(
            {
                "date": obs_date,
                "county": county,
                "avg_rain_mm": round(float(rain_valid.mean()), 3) if len(rain_valid) > 0 else np.nan,
                "max_rain_mm": round(float(rain_valid.max()), 3) if len(rain_valid) > 0 else np.nan,
                "avg_wind_ms": round(float(wind_valid.mean()), 3) if len(wind_valid) > 0 else np.nan,
                "max_gust_ms": round(float(gust_valid.max()), 3) if len(gust_valid) > 0 else np.nan,
                "n_rain_stations_valid": int(len(rain_valid)),
                "n_wind_stations_valid": int(len(wind_valid)),
                "n_gust_stations_valid": int(len(gust_valid)),
                "n_stations_queried": int(grp["station_id"].nunique()),
            }
        )

    return pd.DataFrame(grouped_rows, columns=expected_cols)


def _fetch_codis_year_with_retry(
    session: requests.Session,
    *,
    station_id: str,
    station_type: str,
    year: int,
    timeout: int = 30,
    max_retries: int = 3,
    rate_limit_sec: float = 0.08,
) -> dict[str, Any]:
    """Fetch an entire calendar year of daily observations for one station in 1 request."""
    yr_start = f"{year:04d}-01-01"
    yr_end = f"{year:04d}-12-31"
    payload = {
        "date": f"{yr_start}T00:00:00.000+08:00",
        "type": "report_month",
        "stn_ID": station_id,
        "stn_type": station_type,
        "more": "",
        "start": f"{yr_start}T00:00:00",
        "end": f"{yr_end}T23:59:59",
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if rate_limit_sec > 0:
                time.sleep(rate_limit_sec)
            resp = session.post(CODIS_STATION_DATA_URL, data=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            backoff = max(0.3, rate_limit_sec) * (2**attempt)
            logger.warning(
                "CODiS yearly fetch failed (%s %s %04d, attempt %d/%d): %s",
                station_type,
                station_id,
                year,
                attempt,
                max_retries,
                exc,
            )
            time.sleep(backoff)

    raise RuntimeError(
        f"Failed fetching CODiS yearly data for {station_type}/{station_id} {year:04d}"
    ) from last_err


def fetch_historical_weather_for_dates(
    target_dates: list[str],
    counties: list[str],
    *,
    raw_dir: Path | None = None,
    use_cache: bool = True,
    rate_limit_sec: float = 0.08,
    timeout: int = 30,
    max_workers: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch CODiS daily weather for all active stations in `counties` on `target_dates`.

    Uses full-year single-request batching (`data/raw/cwa_weather/codis_yearly/`)
    with polite bounded concurrency so nationwide 22-county runs complete in minutes
    and repeated runs require zero network calls.
    """
    load_env()
    root = get_project_root()
    base_raw = raw_dir if raw_dir is not None else root / "data" / "raw" / "cwa_weather"
    yearly_cache_dir = base_raw / "codis_yearly"
    yearly_cache_dir.mkdir(parents=True, exist_ok=True)

    canonical_counties = [normalize_county(c) for c in counties]
    catalog = fetch_codis_station_catalog(raw_dir=base_raw, use_cache=use_cache, timeout=timeout)
    sub_catalog = catalog[catalog["county"].isin(canonical_counties)].copy()

    # Group target dates by calendar year (1 CODiS request returns all 365/366 days!)
    year_to_dates: dict[int, set[str]] = {}
    for d_str in sorted(set(target_dates)):
        d_obj = date.fromisoformat(d_str)
        year_to_dates.setdefault(d_obj.year, set()).add(d_str)

    tasks: list[tuple[int, str, str, str, str, set[str]]] = []
    for yr, dates_in_year in sorted(year_to_dates.items()):
        min_d = min(dates_in_year)
        max_d = max(dates_in_year)
        active_stns = sub_catalog[
            (sub_catalog["start_date"] <= max_d) & (sub_catalog["end_date"] >= min_d)
        ]
        logger.info(
            "Year %04d (%d target days): scheduling %d active stations across %d counties",
            yr,
            len(dates_in_year),
            len(active_stns),
            len(canonical_counties),
        )
        for _, stn in active_stns.iterrows():
            tasks.append(
                (
                    yr,
                    str(stn["station_id"]),
                    str(stn["station_type"]),
                    str(stn["station_name"]),
                    str(stn["county"]),
                    dates_in_year,
                )
            )

    thread_local = threading.local()

    def _get_thread_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = _build_codis_session()
            thread_local.session = sess
        return sess

    def _process_one(
        task: tuple[int, str, str, str, str, set[str]],
    ) -> tuple[list[dict[str, Any]], bool]:
        yr, sid, stype, sname, county, dates_in_year = task
        cache_file = yearly_cache_dir / f"{stype}_{sid}_{yr:04d}.json"
        fetched_live_flag = False
        if use_cache and cache_file.exists():
            resp_json = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            resp_json = _fetch_codis_year_with_retry(
                _get_thread_session(),
                station_id=sid,
                station_type=stype,
                year=yr,
                timeout=timeout,
                rate_limit_sec=rate_limit_sec,
            )
            cache_file.write_text(json.dumps(resp_json, ensure_ascii=False), encoding="utf-8")
            fetched_live_flag = True

        rows = extract_daily_obs_from_codis_response(
            resp_json,
            station_id=sid,
            station_name=sname,
            station_type=stype,
            county=county,
            target_dates=dates_in_year,
        )
        return rows, fetched_live_flag

    all_station_rows: list[dict[str, Any]] = []
    fetched_live = 0
    failed_count = 0
    total_tasks = len(tasks)

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futures = [executor.submit(_process_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), start=1):
            try:
                rows, was_live = fut.result()
                all_station_rows.extend(rows)
                if was_live:
                    fetched_live += 1
            except Exception as exc:
                failed_count += 1
                logger.error("Station-year task failed: %s", exc)
            if idx % 500 == 0 or idx == total_tasks:
                logger.info(
                    "CODiS progress: %d/%d station-years done (live=%d, cached=%d, failed=%d)",
                    idx,
                    total_tasks,
                    fetched_live,
                    idx - fetched_live - failed_count,
                    failed_count,
                )

    logger.info(
        "CODiS station-year queries complete: %d total (%d live HTTP, %d cached, %d failed), %d station-day rows",
        total_tasks,
        fetched_live,
        total_tasks - fetched_live - failed_count,
        failed_count,
        len(all_station_rows),
    )

    station_daily_df = pd.DataFrame(
        all_station_rows,
        columns=[
            "date",
            "county",
            "station_id",
            "station_name",
            "station_type",
            "rain_mm",
            "avg_wind_ms",
            "max_gust_ms",
        ],
    )
    if not station_daily_df.empty:
        alt_lookup = (
            sub_catalog.drop_duplicates(subset=["station_id"])
            .set_index("station_id")["altitude"]
            .to_dict()
        )
        station_daily_df["altitude"] = pd.to_numeric(
            station_daily_df["station_id"].map(alt_lookup), errors="coerce"
        )
        station_daily_df = station_daily_df.sort_values(
            ["date", "county", "station_type", "station_id"]
        ).reset_index(drop=True)

    p_cfg = load_pipeline_config()
    wind_max_alt = p_cfg.get("weather_aggregation", {}).get("wind_max_altitude_m", 500.0)
    county_daily_df = aggregate_station_daily_to_county(
        station_daily_df, wind_max_altitude_m=wind_max_alt
    )
    return station_daily_df, county_daily_df


class CWAOpenDataClient:
    """Secure REST client for CWA OpenData API (https://opendata.cwa.gov.tw/).

    Reads `CWA_API_KEY` exclusively from `.env` / environment variables.
    Used for real-time station snapshots (O-A0001-001, O-A0002-001, O-A0003-001)
    and live typhoon warnings (W-C0034-001).
    """

    def __init__(self, *, timeout: int = 30, env_path: Path | None = None) -> None:
        self._api_key = get_cwa_api_key(required=True, env_path=env_path)
        self._timeout = timeout
        self._session = build_retry_session()

    def fetch_dataset(self, dataset_id: str, **params: Any) -> dict[str, Any]:
        url = f"{CWA_OPENDATA_BASE_URL}/{dataset_id}"
        query_params = {"Authorization": self._api_key, "format": "JSON", **params}
        resp = self._session.get(url, params=query_params, timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()

    def fetch_realtime_auto_weather(self) -> dict[str, Any]:
        return self.fetch_dataset("O-A0001-001")

    def fetch_realtime_auto_rain(self) -> dict[str, Any]:
        return self.fetch_dataset("O-A0002-001")

    def fetch_realtime_surface_stations(self) -> dict[str, Any]:
        return self.fetch_dataset("O-A0003-001")

    def fetch_typhoon_warning(self) -> dict[str, Any]:
        return self.fetch_dataset("W-C0034-001")


def run_fetch_cwa_weather(
    *,
    counties: list[str] | None = None,
    typhoon_list_path: Path | None = None,
    use_cache: bool = True,
) -> tuple[Path, Path]:
    """Run CLI pipeline to fetch CODiS multi-station weather and aggregate by county."""
    cfg = load_pipeline_config()
    root = get_project_root()
    interim_dir = root / cfg["paths"]["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)

    typhoon_csv = (
        typhoon_list_path
        if typhoon_list_path is not None
        else interim_dir / "typhoon_land_warnings.csv"
    )
    if not typhoon_csv.exists():
        raise FileNotFoundError(
            f"Typhoon land-warning list not found at {typhoon_csv}. "
            "Run `python -m src.etl.fetch_typhoon_list` first."
        )

    typhoon_df = pd.read_csv(typhoon_csv, dtype=str)
    target_dates = sorted(typhoon_df["date"].dropna().unique().tolist())

    if counties is None:
        mode = cfg["scope"]["mode"]
        cfg_counties = cfg["scope"][mode]["counties"]
        counties = get_all_counties() if cfg_counties == "all_22" else list(cfg_counties)

    rate_limit = float(os.getenv("HTTP_RATE_LIMIT_SECONDS", "0.08"))
    timeout = int(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
    max_workers = int(os.getenv("CODIS_MAX_WORKERS", "6"))

    station_df, county_df = fetch_historical_weather_for_dates(
        target_dates=target_dates,
        counties=counties,
        use_cache=use_cache,
        rate_limit_sec=rate_limit,
        timeout=timeout,
        max_workers=max_workers,
    )

    station_out = interim_dir / "weather_station_daily.csv"
    county_out = interim_dir / "weather_county_daily.csv"
    station_df.to_csv(station_out, index=False, encoding="utf-8-sig")
    county_df.to_csv(county_out, index=False, encoding="utf-8-sig")

    logger.info("Saved station-day weather (%d rows) -> %s", len(station_df), station_out)
    logger.info("Saved county-day weather  (%d rows) -> %s", len(county_df), county_out)
    return station_out, county_out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Fetch CODiS multi-station daily observations and aggregate by county."
    )
    parser.add_argument(
        "--counties",
        nargs="+",
        default=None,
        help="Target counties (default from configs/pipeline_config.yaml, e.g. 臺南市)",
    )
    parser.add_argument(
        "--typhoon-list",
        type=Path,
        default=None,
        help="Path to typhoon_land_warnings.csv",
    )
    parser.add_argument("--no-cache", action="store_true", help="Ignore local CODiS cache")
    args = parser.parse_args(argv)

    station_out, county_out = run_fetch_cwa_weather(
        counties=args.counties,
        typhoon_list_path=args.typhoon_list,
        use_cache=not args.no_cache,
    )
    print(f"Station-day observations saved: {station_out}")
    print(f"County-day aggregates saved:    {county_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
