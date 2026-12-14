"""Fetch Taiwan government office calendar (weekends, national holidays, makeup workdays).

Provides exact `is_weekend_or_holiday` (1/0) control variable matching official
DGPA Republic of China Government Administrative Agency Work Calendar.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config_loader import get_project_root, load_env, load_pipeline_config
from src.utils.http_client import build_retry_session

logger = logging.getLogger(__name__)

# Official DGPA work calendar structured JSON mirror (open data mirror of data.gov.tw #14718)
CALENDAR_JSON_URL_TEMPLATE = "https://cdn.jsdelivr.net/gh/ruyut/TaiwanCalendar/data/{year}.json"


def fetch_calendar_for_years(
    years: list[int],
    *,
    raw_dir: Path | None = None,
    use_cache: bool = True,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch and combine Taiwan calendar records for the specified years."""
    load_env()
    root = get_project_root()
    cache_dir = raw_dir if raw_dir is not None else root / "data" / "raw" / "calendar"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    session = build_retry_session()

    for yr in sorted(set(years)):
        cache_path = cache_dir / f"taiwan_calendar_{yr}.json"
        if use_cache and cache_path.exists():
            entries = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            url = CALENDAR_JSON_URL_TEMPLATE.format(year=yr)
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            entries = resp.json()
            cache_path.write_text(
                json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        for item in entries:
            raw_d = str(item.get("date", "")).strip()
            if len(raw_d) == 8 and raw_d.isdigit():
                iso_d = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
            else:
                iso_d = raw_d[:10]
            rows.append(
                {
                    "date": iso_d,
                    "is_weekend_or_holiday": 1 if bool(item.get("isHoliday")) else 0,
                    "day_of_week_zh": str(item.get("week", "")).strip(),
                    "calendar_description": str(item.get("description", "")).strip(),
                }
            )

    df = pd.DataFrame(
        rows,
        columns=["date", "is_weekend_or_holiday", "day_of_week_zh", "calendar_description"],
    )
    if not df.empty:
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def run_fetch_calendar(
    *,
    start_year: int | None = None,
    end_year: int | None = None,
    use_cache: bool = True,
) -> Path:
    cfg = load_pipeline_config()
    mode = cfg["scope"]["mode"]
    scope_cfg = cfg["scope"][mode]
    s_year = start_year if start_year is not None else int(scope_cfg["start_year"])
    e_year = end_year if end_year is not None else int(scope_cfg["end_year"])

    timeout = int(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
    df = fetch_calendar_for_years(
        years=list(range(s_year, e_year + 1)),
        use_cache=use_cache,
        timeout=timeout,
    )

    root = get_project_root()
    interim_dir = root / cfg["paths"]["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    out_path = interim_dir / "taiwan_calendar.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("Saved Taiwan calendar (%d days, %d-%d) -> %s", len(df), s_year, e_year, out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch Taiwan official office holiday calendar.")
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    out_path = run_fetch_calendar(
        start_year=args.start_year,
        end_year=args.end_year,
        use_cache=not args.no_cache,
    )
    print(f"Taiwan calendar saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
