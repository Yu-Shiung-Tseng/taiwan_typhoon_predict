"""Merge multi-source typhoon ETL tables and validated static datasets.

Produces the master modeling dataset keyed strictly on
`(date, county, typhoon_name)` along with a comprehensive data-quality audit
report (`merge_audit_report.json`).

Data-integrity & leakage-prevention guarantees:
  1. Static manual CSVs (`mayors_politics.csv`, `disaster_history.csv`,
     `county_socioecon.csv`) are strictly validated against `configs/data_schemas.yaml`
     before merging. Random or synthetic placeholder data is NEVER injected.
  2. `disaster_history` is shifted strictly by one completed land-warning typhoon
     (`lag-1` per county ordered by `warning_end_date`) so every day of typhoon `k`
     only sees disaster memory from typhoon `k - 1` (zero leakage of current storm).
  3. `county_socioecon` is joined strictly on `(decision_year - 1, county)` per Chen (2024).
  4. `mayors_politics` is interval-joined on `term_start_date <= date <= term_end_date`
     so mid-term transitions / acting mayors / 12-25 inaugurations match accurately.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config_loader import get_project_root, load_county_neighbors, load_pipeline_config
from src.utils.county_normalizer import get_all_counties, normalize_county
from src.utils.schema_validator import validate_csv_file, validate_dataframe

logger = logging.getLogger(__name__)


def _normalize_county_col(df: pd.DataFrame, col: str = "county") -> pd.DataFrame:
    out = df.copy()
    if col in out.columns:
        out[col] = out[col].apply(lambda x: normalize_county(str(x), allow_short_name=False))
    return out


def compute_lag1_disaster_memory(
    typhoon_land_df: pd.DataFrame,
    disaster_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align each `(typhoon_id, county)` to the IMMEDIATELY PRECEDING land-warning typhoon.

    Crucial anti-leakage design:
      - Orders all known land-warning typhoons chronologically by `warning_end_date`
        (falling back to `typhoon_id`).
      - For each county, typhoon `k` receives `prev_casualties` and `prev_agri_loss`
        from typhoon `k - 1` (NEVER from typhoon `k` itself, and NEVER from an earlier
        day of the same typhoon).
    """
    if disaster_df.empty:
        return pd.DataFrame(
            columns=["typhoon_id", "county", "prev_casualties", "prev_agri_loss", "prev_typhoon_id"]
        )

    dis = _normalize_county_col(disaster_df.copy())
    dis["typhoon_id"] = dis["typhoon_id"].astype(str).str.strip()
    dis["casualties_total"] = pd.to_numeric(dis["casualties_total"], errors="coerce")
    dis["agri_crop_loss_10m_twd"] = pd.to_numeric(dis["agri_crop_loss_10m_twd"], errors="coerce")

    # Build chronological sequence of all typhoons present in disaster_history or target list
    ty_dates = (
        typhoon_land_df.groupby("typhoon_id", as_index=False)["date"]
        .max()
        .rename(columns={"date": "warning_end_date"})
    )
    ty_dates["typhoon_id"] = ty_dates["typhoon_id"].astype(str).str.strip()

    dis_order = dis[["typhoon_id", "warning_end_date"]].drop_duplicates(subset=["typhoon_id"])
    combined_ty = (
        pd.concat([dis_order, ty_dates], ignore_index=True)
        .drop_duplicates(subset=["typhoon_id"], keep="first")
        .sort_values(["warning_end_date", "typhoon_id"])
        .reset_index(drop=True)
    )

    ordered_ids = combined_ty["typhoon_id"].tolist()
    prev_map: dict[str, str | None] = {
        tid: (ordered_ids[idx - 1] if idx > 0 else None) for idx, tid in enumerate(ordered_ids)
    }

    lookup = dis.set_index(["typhoon_id", "county"])[
        ["casualties_total", "agri_crop_loss_10m_twd"]
    ].to_dict("index")

    target_tids = sorted(typhoon_land_df["typhoon_id"].astype(str).str.strip().unique())
    counties = sorted(dis["county"].unique())

    rows: list[dict[str, Any]] = []
    for tid in target_tids:
        prev_tid = prev_map.get(tid)
        for county in counties:
            prev_vals = lookup.get((prev_tid, county)) if prev_tid is not None else None
            rows.append(
                {
                    "typhoon_id": tid,
                    "county": county,
                    "prev_typhoon_id": prev_tid,
                    "prev_casualties": (
                        float(prev_vals["casualties_total"]) if prev_vals is not None else np.nan
                    ),
                    "prev_agri_loss": (
                        float(prev_vals["agri_crop_loss_10m_twd"])
                        if prev_vals is not None
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def join_mayor_by_term(
    base_df: pd.DataFrame,
    mayors_df: pd.DataFrame,
) -> pd.DataFrame:
    """Interval-join each `(date, county)` to the mayor serving on `date`."""
    mayor_cols = [
        "mayor_name",
        "mayor_party",
        "mayor_gender",
        "birth_date",
        "election_year",
        "term_start_date",
        "term_end_date",
        "term_total_years",
        "is_acting",
        "corp_donation_ratio",
    ]
    out = base_df.copy()
    if mayors_df.empty:
        for col in mayor_cols:
            out[col] = np.nan
        return out

    mayors = _normalize_county_col(mayors_df.copy())
    # Ensure exact string ISO date comparison
    mayors["term_start_date"] = mayors["term_start_date"].astype(str).str.strip().str[:10]
    mayors["term_end_date"] = mayors["term_end_date"].astype(str).str.strip().str[:10]

    matched_records: list[dict[str, Any]] = []
    for _, row in out.iterrows():
        c = row["county"]
        d = str(row["date"])[:10]
        hits = mayors[
            (mayors["county"] == c)
            & (mayors["term_start_date"] <= d)
            & (mayors["term_end_date"] >= d)
        ]
        if len(hits) == 0:
            matched_records.append({col: np.nan for col in mayor_cols})
        else:
            if len(hits) > 1:
                logger.warning(
                    "Multiple mayor terms matched (%s, %s); selecting latest term_start_date",
                    c,
                    d,
                )
                hits = hits.sort_values("term_start_date", ascending=False)
            hit = hits.iloc[0]
            matched_records.append({col: hit.get(col, np.nan) for col in mayor_cols})

    matched_df = pd.DataFrame(matched_records, index=out.index)
    return pd.concat([out, matched_df], axis=1)


def compute_neighbor_holiday_flag(
    df: pd.DataFrame,
    neighbors_map: dict[str, list[str]],
) -> pd.Series:
    """Compute whether any adjacent county declared a holiday on the same `(date, typhoon_name)`.

    Returns NaN when no adjacent county is present in the dataset (e.g., single-county MVP
    or isolated islands Jinmen/Lienchiang), preventing false 0s.
    """
    if "is_holiday" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")

    lookup = df.set_index(["date", "typhoon_name", "county"])["is_holiday"].to_dict()
    flags: list[float] = []
    for _, row in df.iterrows():
        adj_counties = neighbors_map.get(row["county"], [])
        adj_vals = [
            lookup[(row["date"], row["typhoon_name"], adj)]
            for adj in adj_counties
            if (row["date"], row["typhoon_name"], adj) in lookup
            and pd.notna(lookup[(row["date"], row["typhoon_name"], adj)])
        ]
        if not adj_vals:
            flags.append(np.nan)
        else:
            flags.append(1.0 if any(int(v) == 1 for v in adj_vals) else 0.0)
    return pd.Series(flags, index=df.index, dtype="float64")


def merge_datasets(
    *,
    typhoon_df: pd.DataFrame,
    weather_county_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    counties: list[str],
    mayors_df: pd.DataFrame | None = None,
    disaster_df: pd.DataFrame | None = None,
    socioecon_df: pd.DataFrame | None = None,
    neighbors_map: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge all sources into the unified panel keyed by `(date, county, typhoon_name)`."""
    canonical_counties = [normalize_county(c) for c in counties]

    # 1. Primary key backbone: (date, county, typhoon_name)
    ty = typhoon_df.copy()
    ty["typhoon_id"] = ty["typhoon_id"].astype(str).str.strip()
    ty["date"] = ty["date"].astype(str).str.strip().str[:10]
    ty["typhoon_name"] = ty["typhoon_name"].astype(str).str.strip()

    county_grid = pd.DataFrame({"county": canonical_counties})
    base = ty[["date", "typhoon_id", "typhoon_name", "typhoon_name_en", "intensity"]].merge(
        county_grid, how="cross"
    )
    base = base[
        ["date", "county", "typhoon_name", "typhoon_id", "typhoon_name_en", "intensity"]
    ].drop_duplicates(subset=["date", "county", "typhoon_name"])

    # 2. Join DGPA holiday labels
    hol = _normalize_county_col(holidays_df.copy())
    hol["date"] = hol["date"].astype(str).str.strip().str[:10]
    hol["is_holiday"] = pd.to_numeric(hol["is_holiday"], errors="coerce").astype("Int64")
    base = base.merge(
        hol[
            [
                "date",
                "county",
                "typhoon_name",
                "is_holiday",
                "raw_announcement",
                "needs_manual_review",
            ]
        ],
        on=["date", "county", "typhoon_name"],
        how="left",
    )

    # 3. Join county-day aggregated weather
    wx = _normalize_county_col(weather_county_df.copy())
    wx["date"] = wx["date"].astype(str).str.strip().str[:10]
    base = base.merge(wx, on=["date", "county"], how="left")

    # 4. Join official calendar (is_weekend_or_holiday)
    cal = calendar_df.copy()
    cal["date"] = cal["date"].astype(str).str.strip().str[:10]
    base = base.merge(
        cal[["date", "is_weekend_or_holiday", "calendar_description"]],
        on="date",
        how="left",
    )

    # 5. Join static mayors & political background (interval join on term dates)
    base = join_mayor_by_term(
        base,
        mayors_df if mayors_df is not None else pd.DataFrame(),
    )

    # 6. Join lag-1 previous land-warning typhoon disaster memory
    if disaster_df is not None and not disaster_df.empty:
        lag1_dis = compute_lag1_disaster_memory(ty, disaster_df)
        base = base.merge(lag1_dis, on=["typhoon_id", "county"], how="left")
    else:
        base["prev_typhoon_id"] = np.nan
        base["prev_casualties"] = np.nan
        base["prev_agri_loss"] = np.nan

    # 7. Join prior-year county socioeconomic control variables
    socio_cols = [
        "dependency_ratio",
        "social_increase_rate",
        "unemployment_rate",
        "service_sector_rate",
        "college_edu_rate",
    ]
    if socioecon_df is not None and not socioecon_df.empty:
        soc = _normalize_county_col(socioecon_df.copy())
        soc["year"] = pd.to_numeric(soc["year"], errors="coerce").astype("Int64")
        for col in socio_cols:
            soc[col] = pd.to_numeric(soc[col], errors="coerce")
        base["prior_year"] = base["date"].str[:4].astype(int) - 1
        base = base.merge(
            soc[["year", "county", *socio_cols]],
            left_on=["prior_year", "county"],
            right_on=["year", "county"],
            how="left",
        ).drop(columns=["year", "prior_year"])
    else:
        for col in socio_cols:
            base[col] = np.nan

    # 8. Optional neighbor holiday flag
    if neighbors_map is not None:
        base["neighbor_holiday_flag"] = compute_neighbor_holiday_flag(base, neighbors_map)
    else:
        base["neighbor_holiday_flag"] = np.nan

    base = base.sort_values(["date", "county", "typhoon_id"]).reset_index(drop=True)

    # Data quality & coverage audit report
    missing_counts = {col: int(base[col].isna().sum()) for col in base.columns}
    holiday_counts = (
        base["is_holiday"].value_counts(dropna=False).to_dict()
        if "is_holiday" in base.columns
        else {}
    )
    audit: dict[str, Any] = {
        "total_rows": int(len(base)),
        "unique_typhoons": int(base["typhoon_id"].nunique()),
        "unique_dates": int(base["date"].nunique()),
        "counties": sorted(base["county"].unique().tolist()),
        "date_range": [
            str(base["date"].min()) if len(base) else None,
            str(base["date"].max()) if len(base) else None,
        ],
        "primary_key_unique": bool(
            not base.duplicated(subset=["date", "county", "typhoon_name"]).any()
        ),
        "label_distribution": {str(k): int(v) for k, v in holiday_counts.items()},
        "manual_review_flagged": int(
            pd.to_numeric(base.get("needs_manual_review", 0), errors="coerce").fillna(0).sum()
        ),
        "static_sources_loaded": {
            "mayors_politics": mayors_df is not None and not mayors_df.empty,
            "disaster_history": disaster_df is not None and not disaster_df.empty,
            "county_socioecon": socioecon_df is not None and not socioecon_df.empty,
        },
        "missing_counts": missing_counts,
    }
    return base, audit


def _load_and_validate_static_csv(
    path: Path,
    schema_name: str,
    *,
    allow_missing: bool,
) -> pd.DataFrame | None:
    if not path.exists():
        if allow_missing:
            logger.warning(
                "Static dataset missing (%s); leaving %s columns as NaN (--allow-missing-static).",
                path,
                schema_name,
            )
            return None
        raise FileNotFoundError(
            f"Required static dataset not found: {path}. "
            f"Populate it from data/templates/{schema_name}_template.csv "
            "or run with --allow-missing-static for partial ETL verification."
        )

    val = validate_csv_file(path, schema_name, allow_empty=False)
    if not val.is_valid:
        raise ValueError(f"Static dataset {path} failed schema validation:\n{val.format_report()}")
    return pd.read_csv(path, dtype=str, keep_default_na=False).replace({"": np.nan})


def run_merge_dataset(
    *,
    counties: list[str] | None = None,
    allow_missing_static: bool = False,
) -> tuple[Path, Path]:
    """Load all interim + static files, validate, merge, and export processed dataset + audit."""
    cfg = load_pipeline_config()
    root = get_project_root()
    interim_dir = root / cfg["paths"]["interim_dir"]
    static_dir = root / cfg["paths"]["raw_dir"] / "static_manual"
    processed_dir = root / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    if counties is None:
        mode = cfg["scope"]["mode"]
        cfg_counties = cfg["scope"][mode]["counties"]
        counties = get_all_counties() if cfg_counties == "all_22" else list(cfg_counties)

    typhoon_df = pd.read_csv(interim_dir / "typhoon_land_warnings.csv", dtype=str)
    ty_val = validate_dataframe(typhoon_df, "typhoon_land_warnings", allow_empty=False)
    if not ty_val.is_valid:
        raise ValueError(ty_val.format_report())

    weather_df = pd.read_csv(interim_dir / "weather_county_daily.csv")
    holidays_df = pd.read_csv(interim_dir / "dgpa_holidays.csv", dtype={"date": str})
    hol_val = validate_dataframe(holidays_df, "dgpa_holidays", allow_empty=False)
    if not hol_val.is_valid:
        raise ValueError(hol_val.format_report())

    calendar_df = pd.read_csv(interim_dir / "taiwan_calendar.csv", dtype={"date": str})

    mayors_df = _load_and_validate_static_csv(
        static_dir / "mayors_politics.csv",
        "mayors_politics",
        allow_missing=allow_missing_static,
    )
    disaster_df = _load_and_validate_static_csv(
        static_dir / "disaster_history.csv",
        "disaster_history",
        allow_missing=allow_missing_static,
    )
    socioecon_df = _load_and_validate_static_csv(
        static_dir / "county_socioecon.csv",
        "county_socioecon",
        allow_missing=allow_missing_static,
    )

    neighbors_cfg = load_county_neighbors()
    merged_df, audit = merge_datasets(
        typhoon_df=typhoon_df,
        weather_county_df=weather_df,
        holidays_df=holidays_df,
        calendar_df=calendar_df,
        counties=counties,
        mayors_df=mayors_df,
        disaster_df=disaster_df,
        socioecon_df=socioecon_df,
        neighbors_map=neighbors_cfg["neighbors"],
    )

    out_csv = processed_dir / "merged_dataset.csv"
    out_audit = processed_dir / "merge_audit_report.json"
    merged_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Merged dataset (%d rows) saved -> %s", len(merged_df), out_csv)
    logger.info("Audit report saved -> %s", out_audit)
    return out_csv, out_audit


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Merge CWA weather, DGPA holidays, calendar, and validated static CSVs."
    )
    parser.add_argument("--counties", nargs="+", default=None, help="Target counties")
    parser.add_argument(
        "--allow-missing-static",
        action="store_true",
        help="Allow merging without static manual CSVs (leaves static columns NaN; never fabricates data)",
    )
    args = parser.parse_args(argv)

    out_csv, out_audit = run_merge_dataset(
        counties=args.counties,
        allow_missing_static=args.allow_missing_static,
    )
    print(f"Merged dataset saved: {out_csv}")
    print(f"Audit report saved:   {out_audit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
