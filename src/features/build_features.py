"""Feature engineering pipeline for Typhoon Day-Off Predictor.

Transforms merged county-day records into model-ready features following
Chen (2024) and the project specification:
  1. Statutory relative weather ratios (x 100):
     - `avg_rain_ratio`, `max_rain_ratio` (using county & date-aware legal thresholds)
     - `avg_wind_ratio` (vs. 13.9 m/s), `max_gust_ratio` (vs. 24.5 m/s)
     - `meets_any_legal_std` regime flag (for Model 6 vs. Model 7 analysis)
  2. Mayor & political features:
     - `is_kmt`, `mayor_gender_female`, `mayor_age`, `tenure_ratio`,
       `is_election_period`, `days_to_election`, `corp_donation_ratio`
  3. Disaster memory & socioeconomic controls:
     - `prev_casualties`, `prev_agri_loss`, `dependency_ratio`,
       `social_increase_rate`, `unemployment_rate`, `service_sector_rate`,
       `college_edu_rate`, `is_weekend_or_holiday`, `neighbor_holiday_flag`

Also exports `feature_defaults.json` (county-level & global medians/modes)
for Phase 4 inference CLI and future Web UI optional-field auto-fill.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config_loader import (
    get_county_rain_threshold,
    get_project_root,
    get_wind_thresholds,
    load_county_thresholds,
    load_pipeline_config,
)
from src.utils.county_normalizer import normalize_county

logger = logging.getLogger(__name__)

WEATHER_RATIO_FEATURES: tuple[str, ...] = (
    "avg_rain_ratio",
    "avg_wind_ratio",
    "max_gust_ratio",
)

# Retained in features_dataset.csv for diagnostic inspection, excluded from model training:
# - `max_rain_ratio`: high collinearity with `avg_rain_ratio` (VIF > 5 -> negative sign flip)
# - `days_to_election`: only 66 unique dates across 8 years -> tree models memorize storm dates
DIAGNOSTIC_ONLY_FEATURES: tuple[str, ...] = (
    "max_rain_ratio",
    "days_to_election",
)

POLITICAL_FEATURES: tuple[str, ...] = (
    "is_kmt",
    "mayor_gender_female",
    "mayor_age",
    "tenure_ratio",
    "is_election_period",
    "corp_donation_ratio",
)

REGION_CONTROL_FEATURES: tuple[str, ...] = (
    "region_central",
    "region_south",
    "region_east",
    "region_offshore",
)

DISASTER_MEMORY_FEATURES: tuple[str, ...] = (
    "prev_casualties",
    "prev_agri_loss",
)

SOCIOECON_CONTROL_FEATURES: tuple[str, ...] = (
    "dependency_ratio",
    "social_increase_rate",
    "unemployment_rate",
    "service_sector_rate",
    "college_edu_rate",
    "is_weekend_or_holiday",
)

OPTIONAL_LINKAGE_FEATURES: tuple[str, ...] = ("neighbor_holiday_flag",)

ALL_MODEL_FEATURES: tuple[str, ...] = (
    WEATHER_RATIO_FEATURES
    + POLITICAL_FEATURES
    + REGION_CONTROL_FEATURES
    + DISASTER_MEMORY_FEATURES
    + SOCIOECON_CONTROL_FEATURES
)

# Feature display labels (Chinese + concise English) for reports & SHAP plots
FEATURE_LABELS_ZH: dict[str, str] = {
    "avg_rain_ratio": "平均降雨量比標準 (%)",
    "max_rain_ratio": "最大降雨量比標準 (%)",
    "avg_wind_ratio": "平均風力比標準 (%)",
    "max_gust_ratio": "最大陣風比標準 (%)",
    "is_kmt": "國民黨籍首長",
    "mayor_gender_female": "女性首長",
    "mayor_age": "首長當下年齡",
    "tenure_ratio": "現任經歷比率 (%)",
    "is_election_period": "選舉年或其前一年",
    "days_to_election": "距下次縣市長選舉天數",
    "corp_donation_ratio": "企業政治獻金比率 (%)",
    "region_central": "中部縣市（相對北部）",
    "region_south": "南部縣市（相對北部）",
    "region_east": "東部縣市（相對北部）",
    "region_offshore": "離島縣市（相對北部）",
    "prev_casualties": "前次陸警傷亡失蹤數",
    "prev_agri_loss": "前次陸警農產損失 (千萬元)",
    "dependency_ratio": "前一年扶養比 (%)",
    "social_increase_rate": "前一年社會增加率 (‰)",
    "unemployment_rate": "前一年失業率 (%)",
    "service_sector_rate": "前一年服務業就業率 (%)",
    "college_edu_rate": "前一年大專以上教育率 (%)",
    "is_weekend_or_holiday": "當日是否例假日",
    "neighbor_holiday_flag": "相鄰縣市連動放假",
}

_REGION_CODE_MAP: dict[str, str] = {
    "中部": "region_central",
    "南部": "region_south",
    "東部": "region_east",
    "離島": "region_offshore",
}


def compute_region_controls(county: str, thresholds_cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Return macro-region indicator flags (Northern Taiwan = reference baseline)."""
    cfg = thresholds_cfg if thresholds_cfg is not None else load_county_thresholds()
    canon = normalize_county(county)
    region_zh = str(cfg["counties"].get(canon, {}).get("region", "北部"))
    return {
        col: (1.0 if _REGION_CODE_MAP.get(region_zh) == col else 0.0)
        for col in REGION_CONTROL_FEATURES
    }


def compute_election_features(
    obs_date_str: str,
    election_dates: dict[int | str, str],
) -> tuple[int, int]:
    """Return `(is_election_period, days_to_election)` for an ISO date string.

    Per Chen (2024 Table 2):
      - `is_election_period = 1` if decision year is a county/mayor election year
        OR the year immediately preceding an election year; 0 otherwise.
      - `days_to_election`: non-negative days until the next county/mayor election.
    """
    obs_dt = date.fromisoformat(str(obs_date_str)[:10])
    parsed_elections = sorted(date.fromisoformat(str(v)[:10]) for v in election_dates.values())
    election_years = {d.year for d in parsed_elections}

    is_elec_period = 1 if (obs_dt.year in election_years or (obs_dt.year + 1) in election_years) else 0

    future_elections = [d for d in parsed_elections if d >= obs_dt]
    if future_elections:
        days_to_elec = (future_elections[0] - obs_dt).days
    else:
        # Fallback if obs_date is beyond configured election table: estimate next 4-yr Nov cycle
        last_elec = parsed_elections[-1]
        years_ahead = ((obs_dt.year - last_elec.year) // 4 + 1) * 4
        est_next = date(last_elec.year + years_ahead, last_elec.month, min(last_elec.day, 28))
        days_to_elec = max(0, (est_next - obs_dt).days)

    return is_elec_period, days_to_elec


def compute_tenure_ratio(
    obs_date_str: str,
    *,
    election_year: Any,
    term_start_date: Any,
    term_total_years: Any,
) -> float:
    """Compute Chen (2024) `tenure_ratio = (elapsed_years / term_total_years) * 100`.

    Matches Chen (2024 Table 2): e.g. a mayor elected in 2014 (inaugurated 2014-12-25)
    for a 4-year term has tenure_ratio = 25.0 in 2015, 50.0 in 2016, 75.0 in 2017,
    100.0 in 2018. For mid-term by-elections/acting starts (non-December inauguration),
    uses fractional elapsed years clamped to [0, 100].
    """
    if pd.isna(term_total_years) or float(term_total_years) <= 0:
        return float("nan")
    total_yrs = float(term_total_years)
    obs_dt = date.fromisoformat(str(obs_date_str)[:10])

    if not pd.isna(term_start_date) and str(term_start_date).strip():
        start_dt = date.fromisoformat(str(term_start_date).strip()[:10])
        if start_dt.month == 12 and not pd.isna(election_year):
            # Standard Taiwan Dec 25 inauguration -> exact Chen (2024) annual ratio
            elapsed = max(0.0, float(obs_dt.year - int(float(election_year))))
        else:
            elapsed = max(0.0, (obs_dt - start_dt).days / 365.25)
    elif not pd.isna(election_year):
        elapsed = max(0.0, float(obs_dt.year - int(float(election_year))))
    else:
        return float("nan")

    ratio = (elapsed / total_yrs) * 100.0
    return round(float(np.clip(ratio, 0.0, 100.0)), 2)


def compute_mayor_age(obs_date_str: str, birth_date_val: Any) -> float:
    """Return mayor's age in years on `obs_date_str`, or NaN if birth_date is missing."""
    if pd.isna(birth_date_val) or not str(birth_date_val).strip():
        return float("nan")
    obs_dt = date.fromisoformat(str(obs_date_str)[:10])
    birth_dt = date.fromisoformat(str(birth_date_val).strip()[:10])
    return round((obs_dt - birth_dt).days / 365.25, 2)


def build_weather_ratios_for_record(
    *,
    county: str,
    avg_rain_mm: float | None,
    max_rain_mm: float | None,
    avg_wind_ms: float | None,
    max_gust_ms: float | None,
    as_of_date: str | date | None = None,
    thresholds_cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute statutory relative weather ratios (x 100) for a single observation or forecast.

    Shared between training (`build_features.py`) and live inference (`predict.py`) to
    guarantee 100% identical feature scaling without train/serve skew.
    """
    cfg = thresholds_cfg if thresholds_cfg is not None else load_county_thresholds()
    rain_std = get_county_rain_threshold(county, as_of_date=as_of_date, thresholds_config=cfg)
    wind_cfg = get_wind_thresholds(cfg)
    wind_std = wind_cfg["avg_wind_7_ms"]
    gust_std = wind_cfg["max_gust_10_ms"]

    def _ratio(val: float | None, std: float) -> float:
        if val is None or pd.isna(val):
            return float("nan")
        return round((float(val) / std) * 100.0, 3)

    avg_rain_r = _ratio(avg_rain_mm, rain_std)
    max_rain_r = _ratio(max_rain_mm, rain_std)
    avg_wind_r = _ratio(avg_wind_ms, wind_std)
    max_gust_r = _ratio(max_gust_ms, gust_std)

    # Legal standard check per Chen (2024 p. 61 & p. 66):
    # avg rain, avg wind (7 Beaufort), or max gust (10 Beaufort) >= 100% of statutory standard
    meets_rain = int(not np.isnan(avg_rain_r) and avg_rain_r >= 100.0)
    meets_wind = int(not np.isnan(avg_wind_r) and avg_wind_r >= 100.0)
    meets_gust = int(not np.isnan(max_gust_r) and max_gust_r >= 100.0)
    meets_any = int(meets_rain or meets_wind or meets_gust)

    return {
        "effective_rain_threshold_mm": rain_std,
        "avg_rain_ratio": avg_rain_r,
        "max_rain_ratio": max_rain_r,
        "avg_wind_ratio": avg_wind_r,
        "max_gust_ratio": max_gust_r,
        "met_avg_rain_std": float(meets_rain),
        "met_avg_wind_std": float(meets_wind),
        "met_max_gust_std": float(meets_gust),
        "meets_any_legal_std": float(meets_any),
    }


def build_features(
    merged_df: pd.DataFrame,
    *,
    thresholds_cfg: dict[str, Any] | None = None,
    pipeline_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Transform `merged_dataset.csv` into model-ready feature table."""
    if merged_df.empty:
        raise ValueError("Cannot build features from an empty DataFrame.")

    t_cfg = thresholds_cfg if thresholds_cfg is not None else load_county_thresholds()
    p_cfg = pipeline_cfg if pipeline_cfg is not None else load_pipeline_config()
    election_dates: dict[Any, str] = p_cfg["election_dates"]

    df = merged_df.copy()
    df["county"] = df["county"].apply(lambda x: normalize_county(str(x), allow_short_name=False))
    df["date"] = df["date"].astype(str).str.strip().str[:10]

    # Ensure raw weather columns are numeric
    for col in ("avg_rain_mm", "max_rain_mm", "avg_wind_ms", "max_gust_ms"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    # 1. Weather relative statutory ratios (x 100) + legal threshold compliance flags
    wx_derived = [
        build_weather_ratios_for_record(
            county=row["county"],
            avg_rain_mm=row["avg_rain_mm"],
            max_rain_mm=row["max_rain_mm"],
            avg_wind_ms=row["avg_wind_ms"],
            max_gust_ms=row["max_gust_ms"],
            as_of_date=row["date"],
            thresholds_cfg=t_cfg,
        )
        for _, row in df.iterrows()
    ]
    wx_df = pd.DataFrame(wx_derived, index=df.index)
    for col in wx_df.columns:
        df[col] = wx_df[col]

    # 2. Political & mayor derived features
    if "mayor_party" in df.columns:
        df["is_kmt"] = df["mayor_party"].apply(
            lambda p: np.nan
            if pd.isna(p) or str(p).strip() == ""
            else (1.0 if str(p).strip() == "中國國民黨" else 0.0)
        )
    else:
        df["is_kmt"] = np.nan

    if "mayor_gender" in df.columns:
        df["mayor_gender_female"] = df["mayor_gender"].apply(
            lambda g: np.nan
            if pd.isna(g) or str(g).strip() == ""
            else (1.0 if str(g).strip().upper() == "F" else 0.0)
        )
    else:
        df["mayor_gender_female"] = np.nan

    df["mayor_age"] = [
        compute_mayor_age(row["date"], row.get("birth_date", np.nan))
        for _, row in df.iterrows()
    ]
    df["tenure_ratio"] = [
        compute_tenure_ratio(
            row["date"],
            election_year=row.get("election_year", np.nan),
            term_start_date=row.get("term_start_date", np.nan),
            term_total_years=row.get("term_total_years", np.nan),
        )
        for _, row in df.iterrows()
    ]

    elec_pairs = [compute_election_features(d, election_dates) for d in df["date"]]
    df["is_election_period"] = [p[0] for p in elec_pairs]
    df["days_to_election"] = [p[1] for p in elec_pairs]

    # 2b. Macro-region control indicators (Northern Taiwan = baseline)
    region_rows = [compute_region_controls(c, t_cfg) for c in df["county"]]
    region_df = pd.DataFrame(region_rows, index=df.index)
    for col in REGION_CONTROL_FEATURES:
        df[col] = region_df[col]

    # 3. Coerce remaining numeric modeling columns cleanly
    numeric_cols = (
        "corp_donation_ratio",
        "prev_casualties",
        "prev_agri_loss",
        "dependency_ratio",
        "social_increase_rate",
        "unemployment_rate",
        "service_sector_rate",
        "college_edu_rate",
        "is_weekend_or_holiday",
        "neighbor_holiday_flag",
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "is_holiday" in df.columns:
        df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="coerce")

    return df


def summarize_feature_availability(
    features_df: pd.DataFrame,
    candidate_features: tuple[str, ...] = ALL_MODEL_FEATURES,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Identify usable features (non-null, non-zero variance) and document excluded ones.

    Guarantees transparent reporting without ever fabricating missing static features.
    """
    usable: list[str] = []
    report: dict[str, dict[str, Any]] = {}
    n_rows = len(features_df)

    for col in candidate_features:
        if col not in features_df.columns:
            report[col] = {"status": "excluded", "reason": "column_missing", "non_null": 0}
            continue
        series = pd.to_numeric(features_df[col], errors="coerce")
        non_null = int(series.notna().sum())
        coverage = round(non_null / n_rows, 4) if n_rows > 0 else 0.0
        n_unique = int(series.dropna().nunique())

        if non_null == 0:
            report[col] = {
                "status": "excluded",
                "reason": "all_missing_static_data_pending",
                "non_null": 0,
                "coverage": 0.0,
                "n_unique": 0,
            }
        elif coverage < 0.5:
            report[col] = {
                "status": "excluded",
                "reason": f"low_coverage ({coverage:.1%})",
                "non_null": non_null,
                "coverage": coverage,
                "n_unique": n_unique,
            }
        elif n_unique < 2:
            report[col] = {
                "status": "excluded",
                "reason": "zero_variance",
                "non_null": non_null,
                "coverage": coverage,
                "n_unique": n_unique,
            }
        else:
            usable.append(col)
            report[col] = {
                "status": "active",
                "reason": "ok",
                "non_null": non_null,
                "coverage": coverage,
                "n_unique": n_unique,
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std(ddof=0)), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
            }

    return usable, report


def build_inference_defaults(features_df: pd.DataFrame) -> dict[str, Any]:
    """Export per-county and global median/mode defaults for optional inference inputs."""
    global_defaults: dict[str, Any] = {}
    for col in ALL_MODEL_FEATURES + OPTIONAL_LINKAGE_FEATURES:
        if col in features_df.columns:
            s = pd.to_numeric(features_df[col], errors="coerce").dropna()
            if len(s) > 0:
                global_defaults[col] = round(float(s.median()), 4)

    county_defaults: dict[str, dict[str, Any]] = {}
    if "county" in features_df.columns:
        sorted_df = features_df.sort_values("date")
        for county, grp in sorted_df.groupby("county"):
            c_dict: dict[str, Any] = {}
            # For slow-changing mayor/socioecon features, prefer most recent non-null value
            latest_cols = (
                "mayor_name",
                "mayor_party",
                "mayor_gender",
                "is_kmt",
                "mayor_gender_female",
                "mayor_age",
                "tenure_ratio",
                "corp_donation_ratio",
                "dependency_ratio",
                "social_increase_rate",
                "unemployment_rate",
                "service_sector_rate",
                "college_edu_rate",
            )
            for col in latest_cols:
                if col in grp.columns:
                    valid = grp[col].dropna()
                    if len(valid) > 0:
                        val = valid.iloc[-1]
                        c_dict[col] = float(val) if isinstance(val, (int, float, np.number)) else str(val)
            # For previous disaster memory, default to 0.0 or county median if available
            for col in ("prev_casualties", "prev_agri_loss"):
                if col in grp.columns:
                    valid = pd.to_numeric(grp[col], errors="coerce").dropna()
                    if len(valid) > 0:
                        c_dict[col] = round(float(valid.median()), 4)
            county_defaults[str(county)] = c_dict

    return {
        "global_medians": global_defaults,
        "by_county": county_defaults,
        "feature_labels_zh": FEATURE_LABELS_ZH,
    }


def run_build_features(
    *,
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[Path, Path]:
    """Run CLI feature engineering from `merged_dataset.csv` -> `features_dataset.csv`."""
    cfg = load_pipeline_config()
    root = get_project_root()
    processed_dir = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["outputs_models_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    in_csv = input_path if input_path is not None else processed_dir / "merged_dataset.csv"
    if not in_csv.exists():
        raise FileNotFoundError(
            f"Merged dataset not found at {in_csv}. Run `python -m src.etl.merge_dataset` first."
        )

    merged_df = pd.read_csv(in_csv, dtype={"date": str, "typhoon_id": str})
    features_df = build_features(merged_df)
    usable, availability = summarize_feature_availability(features_df)
    defaults = build_inference_defaults(features_df)

    out_csv = output_path if output_path is not None else processed_dir / "features_dataset.csv"
    out_summary = processed_dir / "feature_availability_report.json"
    out_defaults = models_dir / "feature_defaults.json"

    features_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out_summary.write_text(
        json.dumps(
            {
                "n_rows": int(len(features_df)),
                "active_features": usable,
                "feature_details": availability,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_defaults.write_text(json.dumps(defaults, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(
        "Built features (%d rows, %d/%d candidate features active) -> %s",
        len(features_df),
        len(usable),
        len(ALL_MODEL_FEATURES),
        out_csv,
    )
    return out_csv, out_summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build model-ready features from merged dataset.")
    parser.add_argument("--input", type=Path, default=None, help="Path to merged_dataset.csv")
    parser.add_argument("--output", type=Path, default=None, help="Path to output features CSV")
    args = parser.parse_args(argv)

    out_csv, out_summary = run_build_features(input_path=args.input, output_path=args.output)
    print(f"Features dataset saved:      {out_csv}")
    print(f"Feature availability report: {out_summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
