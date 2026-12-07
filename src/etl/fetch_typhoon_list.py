"""Fetch historical land-warning typhoon dates from CWA Typhoon Database (TDB).

Source: https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/
Only typhoons that issued an official LAND typhoon warning (陸上颱風警報) are
retained, matching Chen (2024) and the project specification.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils.config_loader import get_project_root, load_env, load_pipeline_config
from src.utils.schema_validator import validate_dataframe

logger = logging.getLogger(__name__)

TDB_LIST_URL = "https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/get_warning_typhoon"
TDB_REFERER_URL = "https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/"
TDB_DETAIL_URL = "https://rdc28.cwa.gov.tw/TDB/public/typhoon_detail"

_INTENSITY_MAP: dict[str, str] = {
    "w": "輕度",
    "l": "輕度",
    "m": "中度",
    "s": "強烈",
    "輕度": "輕度",
    "中度": "中度",
    "強烈": "強烈",
}

_DT_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}")


def _build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Referer": TDB_REFERER_URL,
        }
    )
    return session


def parse_land_warning_window(detail_html: str) -> tuple[str | None, str | None]:
    """Extract (land_start_datetime, land_end_datetime) from a TDB typhoon detail page.

    Returns (None, None) if the typhoon only had a sea warning (海上警報) with no
    land warning (陸上警報).
    """
    soup = BeautifulSoup(detail_html, "lxml")

    # Prefer structured table parsing over raw text regex where possible
    land_start: str | None = None
    land_end: str | None = None

    for tr in soup.select("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if len(cells) < 2:
            continue
        row_text = " | ".join(cells)
        if "發布時間" in cells[0] and "陸上" in row_text:
            m = re.search(r"陸上\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", row_text)
            if m:
                land_start = m.group(1)
        if "解除時間" in cells[0] and "陸上" in row_text:
            m = re.search(r"陸上\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", row_text)
            if m:
                land_end = m.group(1)

    if land_start and land_end:
        return land_start, land_end

    # Fallback: scan flattened page text
    flat = soup.get_text(" | ", strip=True)
    m_start = re.search(
        r"發布時間.*?陸上\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})",
        flat,
    )
    m_end = re.search(
        r"解除時間.*?陸上\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})",
        flat,
    )
    if m_start:
        land_start = land_start or m_start.group(1)
    if m_end:
        land_end = land_end or m_end.group(1)

    return land_start, land_end


def expand_date_range(start_dt_str: str, end_dt_str: str) -> list[str]:
    """Expand inclusive ISO date strings between two 'YYYY-MM-DD HH:MM:SS' timestamps."""
    start_d = datetime.strptime(start_dt_str[:10], "%Y-%m-%d").date()
    end_d = datetime.strptime(end_dt_str[:10], "%Y-%m-%d").date()
    if end_d < start_d:
        raise ValueError(f"Land warning end date {end_d} precedes start date {start_d}")
    days: list[str] = []
    cur = start_d
    while cur <= end_d:
        days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def fetch_warning_typhoons(
    *,
    start_year: int,
    end_year: int,
    raw_dir: Path | None = None,
    use_cache: bool = True,
    rate_limit_sec: float = 0.4,
    timeout: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch all land-warning typhoons in [start_year, end_year] from CWA TDB.

    Returns:
        (daily_df, summary_df)
        - daily_df matches the `typhoon_land_warnings` schema.
        - summary_df has one row per land-warning typhoon with start/end datetimes.
    """
    load_env()
    root = get_project_root()
    cache_dir = raw_dir if raw_dir is not None else root / "data" / "raw" / "cwa_weather" / "tdb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    list_cache = cache_dir / "tdb_warning_typhoons.json"

    session = _build_session()
    if use_cache and list_cache.exists():
        all_typhoons: list[dict[str, Any]] = json.loads(list_cache.read_text(encoding="utf-8"))
    else:
        resp = session.post(
            TDB_LIST_URL,
            headers={"X-Requested-With": "XMLHttpRequest"},
            timeout=timeout,
        )
        resp.raise_for_status()
        all_typhoons = json.loads(resp.content.decode("utf-8-sig"))
        list_cache.write_text(
            json.dumps(all_typhoons, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    candidates = [
        t
        for t in all_typhoons
        if len(str(t.get("id", ""))) >= 4
        and start_year <= int(str(t["id"])[:4]) <= end_year
    ]
    candidates.sort(key=lambda t: (str(t.get("sea_start_datetime", "")), str(t["id"])))

    daily_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for ty in candidates:
        tid = str(ty["id"]).strip()
        cht_name = str(ty.get("cht_name", "")).strip()
        eng_name = str(ty.get("eng_name", "")).strip().title()
        raw_intensity = str(ty.get("max_intensity", "")).strip().lower()
        intensity = _INTENSITY_MAP.get(raw_intensity, "")

        detail_cache = cache_dir / f"detail_{tid}.html"
        if use_cache and detail_cache.exists():
            detail_html = detail_cache.read_text(encoding="utf-8")
        else:
            time.sleep(rate_limit_sec)
            d_resp = session.get(TDB_DETAIL_URL, params={"typhoon_id": tid}, timeout=timeout)
            d_resp.raise_for_status()
            detail_html = d_resp.text
            detail_cache.write_text(detail_html, encoding="utf-8")

        land_start, land_end = parse_land_warning_window(detail_html)
        if not land_start or not land_end:
            logger.info("Skipping sea-only typhoon %s (%s)", tid, cht_name)
            continue

        dates = expand_date_range(land_start, land_end)
        summary_rows.append(
            {
                "typhoon_id": tid,
                "typhoon_name": cht_name,
                "typhoon_name_en": eng_name,
                "intensity": intensity,
                "sea_start_datetime": ty.get("sea_start_datetime", ""),
                "sea_end_datetime": ty.get("sea_end_datetime", ""),
                "land_start_datetime": land_start,
                "land_end_datetime": land_end,
                "warning_end_date": land_end[:10],
                "land_warning_days": len(dates),
            }
        )
        for d_str in dates:
            daily_rows.append(
                {
                    "typhoon_id": tid,
                    "typhoon_name": cht_name,
                    "typhoon_name_en": eng_name,
                    "date": d_str,
                    "intensity": intensity,
                    "source": "CWA_TDB",
                }
            )

    daily_df = pd.DataFrame(
        daily_rows,
        columns=["typhoon_id", "typhoon_name", "typhoon_name_en", "date", "intensity", "source"],
    )
    if not daily_df.empty:
        daily_df = daily_df.sort_values(["date", "typhoon_id"]).reset_index(drop=True)

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["land_start_datetime", "typhoon_id"]).reset_index(
            drop=True
        )

    return daily_df, summary_df


def run_fetch_typhoon_list(
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    use_cache: bool = True,
) -> tuple[Path, Path]:
    """Run CLI pipeline to fetch, validate, and save land-warning typhoon tables."""
    cfg = load_pipeline_config()
    mode = cfg["scope"]["mode"]
    scope_cfg = cfg["scope"][mode]
    s_year = start_year if start_year is not None else int(scope_cfg["start_year"])
    e_year = end_year if end_year is not None else int(scope_cfg["end_year"])

    rate_limit = float(os.getenv("HTTP_RATE_LIMIT_SECONDS", "0.4"))
    timeout = int(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))

    daily_df, summary_df = fetch_warning_typhoons(
        start_year=s_year,
        end_year=e_year,
        use_cache=use_cache,
        rate_limit_sec=rate_limit,
        timeout=timeout,
    )

    validation = validate_dataframe(daily_df, "typhoon_land_warnings", allow_empty=False)
    if not validation.is_valid:
        raise ValueError(f"Fetched typhoon list failed schema validation:\n{validation.format_report()}")

    root = get_project_root()
    interim_dir = root / cfg["paths"]["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)

    daily_path = interim_dir / "typhoon_land_warnings.csv"
    summary_path = interim_dir / "typhoon_land_summary.csv"
    daily_df.to_csv(daily_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    logger.info(
        "Saved %d land-warning days across %d typhoons (%d-%d) to %s",
        len(daily_df),
        len(summary_df),
        s_year,
        e_year,
        daily_path,
    )
    return daily_path, summary_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch CWA land-warning typhoon date list.")
    parser.add_argument("--start-year", type=int, default=None, help="Start year (default from config)")
    parser.add_argument("--end-year", type=int, default=None, help="End year (default from config)")
    parser.add_argument("--no-cache", action="store_true", help="Force re-download from CWA TDB")
    args = parser.parse_args(argv)

    daily_path, summary_path = run_fetch_typhoon_list(
        start_year=args.start_year,
        end_year=args.end_year,
        use_cache=not args.no_cache,
    )
    print(f"Typhoon land-warning daily list saved: {daily_path}")
    print(f"Typhoon land-warning summary saved:    {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
