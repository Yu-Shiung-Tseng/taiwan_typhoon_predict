"""Scrape and parse historical typhoon day-off decisions from DGPA.

Source: Directorate-General of Personnel Administration (行政院人事行政總處)
        https://www.dgpa.gov.tw/informationlist?uid=374

Label definition (per Chen 2024 & project specification):
  - `is_holiday = 1`: Whole county/city announced suspension of BOTH work and school
                      (including full-day, from noon/afternoon/evening, or weekend
                      "已達停止上班及上課標準").
  - `is_holiday = 0`: Normal work/school, not in warning zone, school-only suspension
                      (照常上班、停止上課), or partial-area/single-school suspension.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.utils.config_loader import get_project_root, load_env, load_pipeline_config
from src.utils.county_normalizer import get_all_counties, normalize_county
from src.utils.schema_validator import validate_dataframe

logger = logging.getLogger(__name__)

DGPA_BASE_URL = "https://www.dgpa.gov.tw/"
DGPA_LIST_URL = "https://www.dgpa.gov.tw/informationlist"
DGPA_UID = "374"

# Matches ROC dates in article titles such as "113年7月25日天然災害停止辦公及上課情形"
_ROC_DATE_PATTERN = re.compile(r"(\d{2,3})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")

# Clauses referring strictly to TOMORROW (date D+1), which appear on date D's evening
# archive snapshot and must NEVER be counted as date D's holiday decision.
_TOMORROW_CLAUSE_PATTERN = re.compile(r"(?:明天|明日)")

# Sub-county entity indicators (districts, townships, villages, schools, institutions)
_SUBREGION_CLAUSE_PATTERN = re.compile(
    r"(?:^[\u4e00-\u9fffA-Za-z0-9（）()\-]{1,14}"
    r"(?:區|鄉|鎮|市|里|村|國小|國中|高中|高職|高工|高商|大學|分校|機關|學校|分部)\s*[:：]|"
    r"部分地區|部分區域|其餘(?:地區|區域|各區)|僅[\u4e00-\u9fff]{1,8}(?:區|鄉|鎮|里|村|山區))"
)

# County-wide suspension (full-day, half-day/evening, or weekend statutory threshold reached)
_COUNTY_SUSPEND_CLAUSE_PATTERN = re.compile(
    r"(?:停止上班[、,，\s及與]*停止上課|已達停止上班[、,，\s及與]*上課標準|"
    r"(?:上午|中午|下午|晚上|\d{1,2}[:：時]\d{0,2}).{0,10}停止上班)"
)

# County-wide normal / non-holiday / school-only suspension patterns
_COUNTY_NORMAL_CLAUSE_PATTERN = re.compile(
    r"(?:尚未列入警戒區|照常上班[、,，\s及與]*照常上課|照常上班[、,，\s及與]*停止上課|"
    r"正常上班[、,，\s及與]*正常上課|正常上班[、,，\s及與]*停止上課|"
    r"未達停止上班[、,，\s及與]*上課標準|照常上班)"
)


def parse_roc_date_from_title(title: str) -> str | None:
    """Convert ROC date in DGPA article title to ISO YYYY-MM-DD."""
    m = _ROC_DATE_PATTERN.search(title)
    if not m:
        return None
    roc_year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    ad_year = roc_year + 1911
    try:
        return date(ad_year, month, day).isoformat()
    except ValueError:
        return None


def parse_dgpa_announcement(raw_text: str) -> tuple[int, int]:
    """Classify a county's DGPA announcement text into `(is_holiday, needs_manual_review)`.

    Splits the archived snapshot for date D into individual sentence clauses and
    strictly ignores `明天`/`明日` clauses (which announce date D+1 and are recorded
    separately on date D+1's DGPA archive). Also distinguishes county-wide suspension
    from sub-region/school-only suspension.

    Returns:
        (is_holiday, needs_manual_review) where both are 0 or 1.
    """
    text = re.sub(r"\s+", " ", (raw_text or "")).strip()
    if not text:
        return 0, 1

    # Split into sentence clauses by Chinese/ASCII sentence punctuation
    clauses = [c.strip() for c in re.split(r"[。；;\n]+", text) if c.strip()]
    if not clauses:
        return 0, 1

    # Retain ONLY clauses describing TODAY (date D); drop TOMORROW (date D+1) announcements
    today_clauses = [c for c in clauses if not _TOMORROW_CLAUSE_PATTERN.search(c)]
    if not today_clauses:
        # Only tomorrow's decision was announced on evening of date D -> today is normal (0)
        return 0, 0

    has_county_suspend = False
    has_county_normal_or_subregion = False
    has_unrecognized = False

    for clause in today_clauses:
        # Sub-region / township / school-specific clause -> never county-wide holiday
        if _SUBREGION_CLAUSE_PATTERN.search(clause):
            has_county_normal_or_subregion = True
            continue

        # Explicit normal / school-only / not-reached clause
        # (Check before suspend so "未達停止上班及上課標準" and "照常上班、停止上課" -> normal)
        if _COUNTY_NORMAL_CLAUSE_PATTERN.search(clause):
            # Guard against single-sentence mixed clause like "上午照常上班、下午停止上班上課"
            if re.search(
                r"(?:中午|下午|晚上|\d{1,2}[:：時]\d{0,2}\s*(?:分)?(?:起|以後|之後)).{0,8}停止上班",
                clause,
            ):
                has_county_suspend = True
            else:
                has_county_normal_or_subregion = True
            continue

        # County-wide suspension (full day, half day, evening, or weekend standard met)
        if _COUNTY_SUSPEND_CLAUSE_PATTERN.search(clause):
            has_county_suspend = True
            continue

        has_unrecognized = True

    if has_county_suspend:
        return 1, 0
    if has_county_normal_or_subregion and not has_unrecognized:
        return 0, 0
    return 0, 1


def parse_nds_html_table(nds_html: str) -> dict[str, str]:
    """Parse an archived DGPA `nds.html` file into `{canonical_county: announcement_text}`."""
    soup = BeautifulSoup(nds_html, "lxml")
    results: dict[str, str] = {}

    for tr in soup.select("tr"):
        cells = tr.find_all(["td", "th"])
        if len(cells) < 2:
            continue
        # DGPA nds.html usually has 2 or 3 columns (region | county | status, or county | status)
        county_candidate: str | None = None
        status_text: str = ""
        for idx, cell in enumerate(cells[:-1]):
            cell_txt = cell.get_text(" ", strip=True)
            try:
                county_candidate = normalize_county(cell_txt, allow_short_name=False)
                status_text = " ".join(c.get_text(" ", strip=True) for c in cells[idx + 1 :]).strip()
                break
            except ValueError:
                continue

        if county_candidate:
            # If a county appears in multiple rows, concatenate cleanly
            if county_candidate in results and status_text:
                results[county_candidate] = f"{results[county_candidate]} {status_text}".strip()
            else:
                results[county_candidate] = status_text

    return results


def _build_dgpa_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }
    )
    return session


def build_dgpa_article_index(
    *,
    min_year: int,
    max_year: int,
    raw_dir: Path,
    use_cache: bool = True,
    rate_limit_sec: float = 0.4,
    timeout: int = 30,
    max_pages: int = 80,
) -> dict[str, dict[str, str]]:
    """Crawl DGPA `uid=374` paginated listing to map ISO date -> `{pid, title, url}`."""
    index_cache = raw_dir / f"dgpa_index_{min_year}_{max_year}.json"
    if use_cache and index_cache.exists():
        return json.loads(index_cache.read_text(encoding="utf-8"))

    session = _build_dgpa_session()
    date_to_article: dict[str, dict[str, str]] = {}

    for page in range(1, max_pages + 1):
        if page > 1:
            time.sleep(rate_limit_sec)
        resp = session.get(
            DGPA_LIST_URL,
            params={"uid": DGPA_UID, "page": page},
            timeout=timeout,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        page_dates: list[str] = []
        found_any_article = False
        for a in soup.select("a[href*='pid=']"):
            href = a.get("href", "")
            title = a.get_text(" ", strip=True)
            if "uid=374" not in href or not title:
                continue
            found_any_article = True
            iso_date = parse_roc_date_from_title(title)
            if not iso_date:
                continue
            page_dates.append(iso_date)
            yr = int(iso_date[:4])
            if min_year <= yr <= max_year:
                m_pid = re.search(r"pid=(\d+)", href)
                pid = m_pid.group(1) if m_pid else ""
                # Prefer the first (most recent updated) entry if duplicate date exists
                if iso_date not in date_to_article:
                    date_to_article[iso_date] = {
                        "pid": pid,
                        "title": title,
                        "url": urljoin(DGPA_BASE_URL, href),
                    }

        if not found_any_article:
            logger.info("Reached end of DGPA list at page %d", page)
            break

        if page_dates and max(int(d[:4]) for d in page_dates) < min_year:
            logger.info(
                "Stopped DGPA pagination at page %d (all entries older than %d)",
                page,
                min_year,
            )
            break

    index_cache.write_text(
        json.dumps(date_to_article, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return date_to_article


def _fetch_nds_html_for_article(
    session: requests.Session,
    *,
    iso_date: str,
    article: dict[str, str],
    raw_dir: Path,
    use_cache: bool = True,
    rate_limit_sec: float = 0.4,
    timeout: int = 30,
) -> str | None:
    pid = article.get("pid", "unknown")
    nds_cache = raw_dir / f"{iso_date}_pid{pid}_nds.html"
    if use_cache and nds_cache.exists():
        return nds_cache.read_text(encoding="utf-8")

    time.sleep(rate_limit_sec)
    det_resp = session.get(article["url"], timeout=timeout)
    det_resp.raise_for_status()
    det_soup = BeautifulSoup(det_resp.text, "lxml")

    # Find the Chinese archived HTML attachment (modern `nds.html` or legacy `XX年XX月XX日...html`)
    nds_href: str | None = None
    fallback_html_href: str | None = None
    for a in det_soup.select("a"):
        link_text = a.get_text(strip=True).lower()
        href = a.get("href", "")
        href_lower = href.lower()
        if "ndse.html" in link_text or "ndse.html" in href_lower:
            continue
        if "nds.html" in link_text or ("fileconversion" in href_lower and "nds.html" in href_lower):
            nds_href = urljoin(DGPA_BASE_URL, href)
            break
        if "fileconversion" in href_lower and ".html" in href_lower and fallback_html_href is None:
            fallback_html_href = urljoin(DGPA_BASE_URL, href)

    nds_href = nds_href or fallback_html_href

    if not nds_href:
        logger.warning("No nds.html attachment found on DGPA page %s (%s)", iso_date, article["url"])
        return None

    time.sleep(rate_limit_sec)
    nds_resp = session.get(nds_href, timeout=timeout)
    nds_resp.raise_for_status()
    # Decode UTF-8 / Big5 reliably
    if nds_resp.encoding and nds_resp.encoding.lower() in ("iso-8859-1", "latin-1"):
        nds_resp.encoding = nds_resp.apparent_encoding or "utf-8"
    nds_html = nds_resp.text
    nds_cache.write_text(nds_html, encoding="utf-8")
    return nds_html


def fetch_dgpa_holidays_for_typhoons(
    typhoon_df: pd.DataFrame,
    counties: list[str],
    *,
    raw_dir: Path | None = None,
    use_cache: bool = True,
    rate_limit_sec: float = 0.4,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch and parse DGPA day-off decisions for every `(date, county, typhoon_name)`."""
    load_env()
    root = get_project_root()
    cache_dir = raw_dir if raw_dir is not None else root / "data" / "raw" / "dgpa_holidays"
    cache_dir.mkdir(parents=True, exist_ok=True)

    canonical_counties = [normalize_county(c) for c in counties]
    years = sorted({int(str(d)[:4]) for d in typhoon_df["date"].dropna()})
    min_year, max_year = min(years), max(years)

    article_index = build_dgpa_article_index(
        min_year=min_year,
        max_year=max_year,
        raw_dir=cache_dir,
        use_cache=use_cache,
        rate_limit_sec=rate_limit_sec,
        timeout=timeout,
    )

    session = _build_dgpa_session()
    date_table_cache: dict[str, dict[str, str]] = {}
    records: list[dict[str, Any]] = []

    unique_typhoon_days = typhoon_df[["date", "typhoon_name"]].drop_duplicates().sort_values(
        ["date", "typhoon_name"]
    )

    for _, row in unique_typhoon_days.iterrows():
        iso_date = str(row["date"])
        typhoon_name = str(row["typhoon_name"])

        if iso_date not in date_table_cache:
            article = article_index.get(iso_date)
            if article is None:
                date_table_cache[iso_date] = {}
            else:
                nds_html = _fetch_nds_html_for_article(
                    session,
                    iso_date=iso_date,
                    article=article,
                    raw_dir=cache_dir,
                    use_cache=use_cache,
                    rate_limit_sec=rate_limit_sec,
                    timeout=timeout,
                )
                date_table_cache[iso_date] = parse_nds_html_table(nds_html) if nds_html else {}

        county_map = date_table_cache[iso_date]
        has_dgpa_page = iso_date in article_index

        for county in canonical_counties:
            if not has_dgpa_page:
                raw_text = "當日人事總處無天然災害停班停課公告（視為正常上班上課）"
                is_holiday, needs_review = 0, 0
            elif county not in county_map:
                raw_text = "當日人事總處僅公告部分警戒縣市，未列本縣市（視為照常上班上課）"
                is_holiday, needs_review = 0, 0
            else:
                raw_text = county_map[county]
                is_holiday, needs_review = parse_dgpa_announcement(raw_text)

            records.append(
                {
                    "date": iso_date,
                    "county": county,
                    "typhoon_name": typhoon_name,
                    "is_holiday": is_holiday,
                    "raw_announcement": raw_text,
                    "needs_manual_review": needs_review,
                }
            )

    df = pd.DataFrame(
        records,
        columns=[
            "date",
            "county",
            "typhoon_name",
            "is_holiday",
            "raw_announcement",
            "needs_manual_review",
        ],
    )
    return df


def run_fetch_dgpa_holidays(
    *,
    counties: list[str] | None = None,
    typhoon_list_path: Path | None = None,
    use_cache: bool = True,
) -> tuple[Path, Path]:
    """Run CLI pipeline to fetch, parse, validate, and export DGPA day-off labels."""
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
    if counties is None:
        mode = cfg["scope"]["mode"]
        cfg_counties = cfg["scope"][mode]["counties"]
        counties = get_all_counties() if cfg_counties == "all_22" else list(cfg_counties)

    rate_limit = float(os.getenv("HTTP_RATE_LIMIT_SECONDS", "0.4"))
    timeout = int(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))

    holidays_df = fetch_dgpa_holidays_for_typhoons(
        typhoon_df=typhoon_df,
        counties=counties,
        use_cache=use_cache,
        rate_limit_sec=rate_limit,
        timeout=timeout,
    )

    validation = validate_dataframe(holidays_df, "dgpa_holidays", allow_empty=False)
    if not validation.is_valid:
        raise ValueError(f"DGPA holidays failed schema validation:\n{validation.format_report()}")

    out_path = interim_dir / "dgpa_holidays.csv"
    review_path = interim_dir / "dgpa_review.csv"
    holidays_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    holidays_df.to_csv(review_path, index=False, encoding="utf-8-sig")

    n_holidays = int(holidays_df["is_holiday"].sum())
    n_review = int(holidays_df["needs_manual_review"].sum())
    logger.info(
        "Saved %d DGPA county-day rows (%d holiday=1, %d flagged for review) -> %s",
        len(holidays_df),
        n_holidays,
        n_review,
        out_path,
    )
    return out_path, review_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Scrape and parse DGPA historical day-off records.")
    parser.add_argument("--counties", nargs="+", default=None, help="Target counties")
    parser.add_argument("--typhoon-list", type=Path, default=None, help="Path to typhoon list CSV")
    parser.add_argument("--no-cache", action="store_true", help="Ignore local DGPA cache")
    args = parser.parse_args(argv)

    out_path, review_path = run_fetch_dgpa_holidays(
        counties=args.counties,
        typhoon_list_path=args.typhoon_list,
        use_cache=not args.no_cache,
    )
    print(f"DGPA day-off labels saved: {out_path}")
    print(f"DGPA manual review table:  {review_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
