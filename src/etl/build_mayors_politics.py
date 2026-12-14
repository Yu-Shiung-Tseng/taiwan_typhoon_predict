"""Build verified 22-county `mayors_politics.csv` (2018-2026) from CEC roster + Control Yuan donations.

Sources:
  - Mayor terms, party affiliation, gender, birth dates: Central Election Commission (CEC)
    election database (`https://db.cec.gov.tw/`) & county government public records.
  - Political donation ratios (`corp_donation_income_twd / total_donation_income_twd * 100`):
    Control Yuan Political Donation Public Platform (`https://ardata.cy.gov.tw/`) via
    structured open-data mirror (`https://lydata.ronny-s3.click/incomes.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config_loader import get_project_root
from src.utils.county_normalizer import normalize_county
from src.utils.http_client import build_retry_session
from src.utils.schema_validator import validate_csv_file

logger = logging.getLogger(__name__)

CONTROL_YUAN_INCOMES_URL = "https://lydata.ronny-s3.click/incomes.csv"

# Verified CEC 2014-2026 roster covering all 22 Taiwan counties for 2018-2025 (including by-elections & acting terms)
# Tuple schema:
# (county, election_year, donation_election_key, mayor_name, mayor_party, mayor_gender,
#  birth_date, term_start_date, term_end_date, term_total_years, is_acting, note)
MAYOR_TERMS_2018_2026: list[tuple[Any, ...]] = [
    # --- 2014 Term serving through 2018-12-24 (covers 2018-07 Maria land warning) ---
    # Note: Control Yuan open CSV (`incomes.csv`) starts from 107年 (2018), so 2014-term corp_donation_ratio is left empty (NaN).
    ("基隆市", 2014, None, "林右昌", "民主進步黨", "M", "1971-03-10", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014（103年獻金未收錄於107-113開放CSV，留空）"),
    ("臺北市", 2014, None, "柯文哲", "無黨籍", "M", "1959-08-06", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014（2018-07仍為無黨籍）"),
    ("新北市", 2014, None, "朱立倫", "中國國民黨", "M", "1961-06-07", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("桃園市", 2014, None, "鄭文燦", "民主進步黨", "M", "1967-07-06", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("新竹市", 2014, None, "林智堅", "民主進步黨", "M", "1975-05-27", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("新竹縣", 2014, None, "邱鏡淳", "中國國民黨", "M", "1949-12-08", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("苗栗縣", 2014, None, "徐耀昌", "中國國民黨", "M", "1955-06-30", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("臺中市", 2014, None, "林佳龍", "民主進步黨", "M", "1964-02-13", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("彰化縣", 2014, None, "魏明谷", "民主進步黨", "M", "1963-03-18", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("南投縣", 2014, None, "林明溱", "中國國民黨", "M", "1951-02-13", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("雲林縣", 2014, None, "李進勇", "民主進步黨", "M", "1951-08-01", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("嘉義市", 2014, None, "涂醒哲", "民主進步黨", "M", "1951-06-17", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("嘉義縣", 2014, None, "張花冠", "民主進步黨", "F", "1954-07-07", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("臺南市", 2014, None, "李孟諺", "無黨籍", "M", "1966-12-12", "2017-09-08", "2018-12-24", 4.0, 1, "代理臺南市長（接替賴清德接任閣揆）"),
    ("高雄市", 2014, None, "許立明", "民主進步黨", "M", "1969-01-17", "2018-04-23", "2018-12-24", 4.0, 1, "代理高雄市長（接替陳菊接任總統府秘書長）"),
    ("屏東縣", 2014, None, "潘孟安", "民主進步黨", "M", "1963-08-15", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("宜蘭縣", 2014, None, "陳金德", "民主進步黨", "M", "1961-09-26", "2017-11-06", "2018-12-24", 4.0, 1, "代理宜蘭縣長"),
    ("花蓮縣", 2014, None, "傅崐萁", "無黨籍", "M", "1962-05-08", "2014-12-25", "2018-09-12", 4.0, 0, "CEC 2014（2018-09-12解職）"),
    ("臺東縣", 2014, None, "黃健庭", "中國國民黨", "M", "1959-11-06", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("澎湖縣", 2014, None, "陳光復", "民主進步黨", "M", "1955-10-25", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("金門縣", 2014, None, "陳福海", "無黨籍", "M", "1963-06-03", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),
    ("連江縣", 2014, None, "劉增應", "中國國民黨", "M", "1958-08-24", "2014-12-25", "2018-12-24", 4.0, 0, "CEC 2014"),

    # --- 2018 Term (107年選舉, 2018-12-25 ~ 2022-12-24) ---
    ("基隆市", 2018, "107年縣(市)長選舉", "林右昌", "民主進步黨", "M", "1971-03-10", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("臺北市", 2018, "107年直轄市市長選舉", "柯文哲", "無黨籍", "M", "1959-08-06", "2018-12-25", "2019-08-05", 4.0, 0, "CEC 2018 (無黨籍當選，2019-08-06創黨前) + Control Yuan 107"),
    ("臺北市", 2018, "107年直轄市市長選舉", "柯文哲", "台灣民眾黨", "M", "1959-08-06", "2019-08-06", "2022-12-24", 4.0, 0, "CEC 2018 (2019-08-06創台灣民眾黨) + Control Yuan 107"),
    ("新北市", 2018, "107年直轄市市長選舉", "侯友宜", "中國國民黨", "M", "1957-06-07", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("桃園市", 2018, "107年直轄市市長選舉", "鄭文燦", "民主進步黨", "M", "1967-07-06", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("新竹市", 2018, "107年縣(市)長選舉", "林智堅", "民主進步黨", "M", "1975-05-27", "2018-12-25", "2022-07-07", 4.0, 0, "CEC 2018 (2022-07-08請辭) + Control Yuan 107"),
    ("新竹市", 2018, None, "陳章賢", "無黨籍", "M", "", "2022-07-08", "2022-12-24", 4.0, 1, "新竹市秘書長代理市長（無選舉專戶、公開資料未列確切生日）"),
    ("新竹縣", 2018, "107年縣(市)長選舉", "楊文科", "中國國民黨", "M", "1951-03-22", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("苗栗縣", 2018, "107年縣(市)長選舉", "徐耀昌", "中國國民黨", "M", "1955-06-30", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("臺中市", 2018, "107年直轄市市長選舉", "盧秀燕", "中國國民黨", "F", "1961-08-31", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("彰化縣", 2018, "107年縣(市)長選舉", "王惠美", "中國國民黨", "F", "1968-11-22", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("南投縣", 2018, "107年縣(市)長選舉", "林明溱", "中國國民黨", "M", "1951-02-13", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("雲林縣", 2018, "107年縣(市)長選舉", "張麗善", "中國國民黨", "F", "1964-01-01", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("嘉義市", 2018, "107年縣(市)長選舉", "黃敏惠", "中國國民黨", "F", "1959-01-20", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("嘉義縣", 2018, "107年縣(市)長選舉", "翁章梁", "民主進步黨", "M", "1965-05-28", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("臺南市", 2018, "107年直轄市市長選舉", "黃偉哲", "民主進步黨", "M", "1963-09-26", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("高雄市", 2018, "107年直轄市市長選舉", "韓國瑜", "中國國民黨", "M", "1957-06-17", "2018-12-25", "2020-06-12", 4.0, 0, "CEC 2018 (2020-06-12罷免解職) + Control Yuan 107"),
    ("高雄市", 2018, None, "楊明州", "無黨籍", "M", "1956-10-13", "2020-06-13", "2020-08-23", 4.0, 1, "代理高雄市長（2020-06-13至2020-08-23）"),
    ("高雄市", 2020, "第3屆高雄市市長補選", "陳其邁", "民主進步黨", "M", "1964-12-23", "2020-08-24", "2022-12-24", 2.33, 0, "CEC 2020補選 (2020-08-24就職) + Control Yuan 109補選"),
    ("屏東縣", 2018, "107年縣(市)長選舉", "潘孟安", "民主進步黨", "M", "1963-08-15", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("宜蘭縣", 2018, "107年縣(市)長選舉", "林姿妙", "中國國民黨", "F", "1952-01-28", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("花蓮縣", 2018, "107年縣(市)長選舉", "徐榛蔚", "中國國民黨", "F", "1968-10-12", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("臺東縣", 2018, "107年縣(市)長選舉", "饒慶鈴", "中國國民黨", "F", "1969-11-23", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("澎湖縣", 2018, "107年縣(市)長選舉", "賴峰偉", "中國國民黨", "M", "1953-09-20", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("金門縣", 2018, "107年縣(市)長選舉", "楊鎮浯", "中國國民黨", "M", "1972-06-26", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),
    ("連江縣", 2018, "107年縣(市)長選舉", "劉增應", "中國國民黨", "M", "1958-08-24", "2018-12-25", "2022-12-24", 4.0, 0, "CEC 2018 + Control Yuan 107"),

    # --- 2022 Term (111年選舉, 2022-12-25 ~ 2026-12-24) ---
    ("基隆市", 2022, "111年縣(市)長選舉", "謝國樑", "中國國民黨", "M", "1975-10-05", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("臺北市", 2022, "111年直轄市市長選舉", "蔣萬安", "中國國民黨", "M", "1978-12-26", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("新北市", 2022, "111年直轄市市長選舉", "侯友宜", "中國國民黨", "M", "1957-06-07", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("桃園市", 2022, "111年直轄市市長選舉", "張善政", "中國國民黨", "M", "1954-06-24", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("新竹市", 2022, "111年縣(市)長選舉", "高虹安", "台灣民眾黨", "F", "1984-01-25", "2022-12-25", "2024-07-25", 4.0, 0, "CEC 2022 (2024-07-26停職) + Control Yuan 111"),
    ("新竹市", 2022, None, "邱臣遠", "台灣民眾黨", "M", "1981-12-11", "2024-07-26", "2025-12-17", 4.0, 1, "新竹市副市長代理市長（2024-07-26起代理至2025-12-17）"),
    ("新竹市", 2022, "111年縣(市)長選舉", "高虹安", "無黨籍", "F", "1984-01-25", "2025-12-18", "2026-12-24", 4.0, 0, "CEC 2022 (2025-12-18復職，無黨籍) + Control Yuan 111"),
    ("新竹縣", 2022, "111年縣(市)長選舉", "楊文科", "中國國民黨", "M", "1951-03-22", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("苗栗縣", 2022, "111年縣(市)長選舉", "鍾東錦", "無黨籍", "M", "1963-01-02", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 (無黨籍當選) + Control Yuan 111"),
    ("臺中市", 2022, "111年直轄市市長選舉", "盧秀燕", "中國國民黨", "F", "1961-08-31", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("彰化縣", 2022, "111年縣(市)長選舉", "王惠美", "中國國民黨", "F", "1968-11-22", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("南投縣", 2022, "111年縣(市)長選舉", "許淑華", "中國國民黨", "F", "1975-10-15", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("雲林縣", 2022, "111年縣(市)長選舉", "張麗善", "中國國民黨", "F", "1964-01-01", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("嘉義市", 2022, "111年縣(市)長選舉", "黃敏惠", "中國國民黨", "F", "1959-01-20", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("嘉義縣", 2022, "111年縣(市)長選舉", "翁章梁", "民主進步黨", "M", "1965-05-28", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("臺南市", 2022, "111年直轄市市長選舉", "黃偉哲", "民主進步黨", "M", "1963-09-26", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("高雄市", 2022, "111年直轄市市長選舉", "陳其邁", "民主進步黨", "M", "1964-12-23", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("屏東縣", 2022, "111年縣(市)長選舉", "周春米", "民主進步黨", "F", "1966-11-01", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("宜蘭縣", 2022, "111年縣(市)長選舉", "林姿妙", "中國國民黨", "F", "1952-01-28", "2022-12-25", "2024-12-30", 4.0, 0, "CEC 2022 (2024-12-31停職) + Control Yuan 111"),
    ("宜蘭縣", 2022, None, "林茂盛", "無黨籍", "M", "", "2024-12-31", "2026-12-24", 4.0, 1, "宜蘭縣副縣長代理縣長（2024-12-31起代理，無選舉專戶、公開資料僅列1967年生）"),
    ("花蓮縣", 2022, "111年縣(市)長選舉", "徐榛蔚", "中國國民黨", "F", "1968-10-12", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("臺東縣", 2022, "111年縣(市)長選舉", "饒慶鈴", "中國國民黨", "F", "1969-11-23", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("澎湖縣", 2022, "111年縣(市)長選舉", "陳光復", "民主進步黨", "M", "1955-10-25", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
    ("金門縣", 2022, "111年縣(市)長選舉", "陳福海", "台灣民眾黨", "M", "1963-06-03", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 (無黨籍當選、2023-04入台灣民眾黨) + Control Yuan 111"),
    ("連江縣", 2022, "111年縣(市)長選舉", "王忠銘", "中國國民黨", "M", "1958-02-27", "2022-12-25", "2026-12-24", 4.0, 0, "CEC 2022 + Control Yuan 111"),
]


def load_or_fetch_control_yuan_donations(cache_path: Path, *, use_cache: bool = True) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load cached Control Yuan mayor donation summary or stream fresh from open data mirror."""
    if use_cache and cache_path.exists():
        records = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        logger.info("Streaming Control Yuan political donations from %s ...", CONTROL_YUAN_INCOMES_URL)
        session = build_retry_session()
        resp = session.get(CONTROL_YUAN_INCOMES_URL, stream=True, timeout=120)
        resp.raise_for_status()
        lines = (line.decode("utf-8-sig", errors="replace") for line in resp.iter_lines())
        reader = csv.DictReader(lines)
        agg: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for row in reader:
            elec = (row.get("選舉名稱") or "").strip()
            if "市長" in elec or "縣長" in elec or "縣(市)長" in elec:
                county_raw = (row.get("縣市") or "").strip()
                cand = (row.get("擬參選人／政黨") or "").strip()
                cat = (row.get("收支科目") or "").strip()
                try:
                    amt = float((row.get("收入金額") or "0").replace(",", ""))
                except ValueError:
                    amt = 0.0
                agg[(elec, county_raw, cand)][1] += amt
                if "營利事業" in cat:
                    agg[(elec, county_raw, cand)][0] += amt
        records = [
            {
                "election": k[0],
                "county": k[1],
                "candidate": k[2],
                "corp": round(v[0], 2),
                "total": round(v[1], 2),
                "ratio": round(v[0] / v[1] * 100.0, 2) if v[1] > 0 else None,
            }
            for k, v in sorted(agg.items())
        ]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in records:
        try:
            c = normalize_county(rec["county"], allow_short_name=False)
        except ValueError:
            c = rec["county"]
        lookup[(rec["election"], c, rec["candidate"])] = rec
    return lookup


def build_mayors_politics_csv(*, use_cache: bool = True) -> Path:
    root = get_project_root()
    static_dir = root / "data" / "raw" / "static_manual"
    static_dir.mkdir(parents=True, exist_ok=True)

    cache_path = static_dir / "control_yuan_mayors_donations.json"
    donations = load_or_fetch_control_yuan_donations(cache_path, use_cache=use_cache)

    rows: list[dict[str, Any]] = []
    for (
        county,
        elec_yr,
        don_key,
        name,
        party,
        gender,
        birth_date,
        start_d,
        end_d,
        total_yrs,
        is_acting,
        note,
    ) in MAYOR_TERMS_2018_2026:
        canon_county = normalize_county(county, allow_short_name=False)
        don = donations.get((don_key, canon_county, name)) if don_key else None
        if don_key and don is None:
            raise KeyError(f"Control Yuan donation record missing for {(don_key, canon_county, name)}")

        rows.append(
            {
                "county": canon_county,
                "election_year": elec_yr,
                "mayor_name": name,
                "mayor_party": party,
                "mayor_gender": gender,
                "birth_date": birth_date,
                "term_start_date": start_d,
                "term_end_date": end_d,
                "term_total_years": total_yrs,
                "is_acting": is_acting,
                "corp_donation_income_twd": don["corp"] if don is not None else "",
                "total_donation_income_twd": don["total"] if don is not None else "",
                "corp_donation_ratio": don["ratio"] if (don is not None and don["ratio"] is not None) else "",
                "data_source_note": note,
            }
        )

    out_path = static_dir / "mayors_politics.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")

    val = validate_csv_file(out_path, "mayors_politics", allow_empty=False)
    if not val.is_valid:
        raise ValueError(f"mayors_politics.csv failed schema validation:\n{val.format_report()}")
    logger.info("Validated and saved %d mayor term records -> %s", len(rows), out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build verified 22-county mayors_politics.csv.")
    parser.add_argument("--no-cache", action="store_true", help="Re-stream Control Yuan CSV")
    args = parser.parse_args(argv)
    out = build_mayors_politics_csv(use_cache=not args.no_cache)
    print(f"Verified mayors_politics.csv saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
