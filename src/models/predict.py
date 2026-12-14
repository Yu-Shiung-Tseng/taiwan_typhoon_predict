"""Phase 4 Inference Engine & CLI for Typhoon Day-Off Predictor.

Receives forecast meteorological values at decision time (e.g., 20:00 the night
before) plus optional political/mayor/calendar overrides, automatically resolves
statutory county thresholds and latest real county defaults for any omitted
optional inputs, and returns:
  - Day-off probability (XGBoost primary + Logistic Regression benchmark)
  - Legal standard status and statutory weather ratios (x 100)
  - Individual TreeSHAP Top-3 (and full) driving factor breakdown
  - Full audit trail of user-supplied vs. auto-filled parameters
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.features.build_features import (
    FEATURE_LABELS_ZH,
    build_weather_ratios_for_record,
    compute_election_features,
    compute_region_controls,
)
from src.utils.config_loader import (
    get_county_rain_threshold,
    get_project_root,
    get_wind_thresholds,
    load_county_thresholds,
    load_pipeline_config,
)
from src.utils.county_normalizer import get_all_counties, normalize_county


class TyphoonDayOffPredictor:
    """Loaded model bundle for fast CLI and Web API inference with SHAP explanations."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        root = get_project_root()
        self.pipeline_cfg = load_pipeline_config()
        self.thresholds_cfg = load_county_thresholds()
        self.models_dir = (
            models_dir
            if models_dir is not None
            else root / self.pipeline_cfg["paths"]["outputs_models_dir"]
        )
        self.reports_dir = (
            reports_dir
            if reports_dir is not None
            else root / self.pipeline_cfg["paths"]["outputs_reports_dir"]
        )

        meta_path = self.models_dir / "model_metadata.json"
        defaults_path = self.models_dir / "feature_defaults.json"
        xgb_path = self.models_dir / "xgb_model.joblib"
        logit_path = self.models_dir / "logistic_sklearn.joblib"

        for p in (meta_path, defaults_path, xgb_path, logit_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Required model artifact missing: {p}. Run `python -m src.models.train` first."
                )

        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.defaults: dict[str, Any] = json.loads(defaults_path.read_text(encoding="utf-8"))
        self.xgb_pipe = joblib.load(xgb_path)
        self.logit_pipe = joblib.load(logit_path)
        self.active_features: list[str] = list(self.metadata["active_features"])

        # Pre-initialize TreeExplainer once for sub-10ms live inference
        self._xgb_imputer = self.xgb_pipe.named_steps["imputer"]
        self._xgb_clf = self.xgb_pipe.named_steps["clf"]
        self._explainer = shap.TreeExplainer(self._xgb_clf)

        # Optional calendar lookup if interim calendar exists
        cal_path = root / self.pipeline_cfg["paths"]["interim_dir"] / "taiwan_calendar.csv"
        self._calendar_map: dict[str, int] = {}
        if cal_path.exists():
            cal_df = pd.read_csv(cal_path, dtype={"date": str})
            self._calendar_map = {
                str(r["date"])[:10]: int(r["is_weekend_or_holiday"])
                for _, r in cal_df.iterrows()
                if pd.notna(r["is_weekend_or_holiday"])
            }

        # Optional historical features dataset for authentic typhoon replay on the Taiwan map
        self._history_path = root / self.pipeline_cfg["paths"]["processed_dir"] / "features_dataset.csv"
        self._history_df: pd.DataFrame | None = None
        self._history_lock = threading.Lock()

    def get_county_profile(self, county: str, *, as_of_date: str | None = None) -> dict[str, Any]:
        """Return statutory thresholds + latest real mayor/background defaults for a county."""
        canon = normalize_county(county)
        rain_std = get_county_rain_threshold(
            canon, as_of_date=as_of_date, thresholds_config=self.thresholds_cfg
        )
        wind_std = get_wind_thresholds(self.thresholds_cfg)
        county_entry = self.thresholds_cfg["counties"][canon]
        c_defaults = dict(self.defaults.get("by_county", {}).get(canon, {}))
        return {
            "county": canon,
            "region": county_entry.get("region", ""),
            "plain_rain_mm": county_entry["plain_mm"],
            "mountain_rain_mm": county_entry.get("mountain_mm"),
            "effective_rain_threshold_mm": rain_std,
            "avg_wind_threshold_ms": wind_std["avg_wind_7_ms"],
            "max_gust_threshold_ms": wind_std["max_gust_10_ms"],
            "threshold_notes": county_entry.get("notes", ""),
            "defaults": c_defaults,
        }

    def list_all_county_profiles(self) -> list[dict[str, Any]]:
        return [self.get_county_profile(c) for c in get_all_counties()]

    def _infer_weekend_or_holiday(self, target_date_str: str) -> int:
        if target_date_str in self._calendar_map:
            return self._calendar_map[target_date_str]
        d_obj = date.fromisoformat(target_date_str)
        return 1 if d_obj.weekday() >= 5 else 0

    def predict(
        self,
        *,
        county: str,
        forecast_avg_rain_mm: float,
        forecast_avg_wind_ms: float,
        forecast_max_gust_ms: float,
        target_date: str | None = None,
        forecast_max_rain_mm: float | None = None,
        mayor_party: str | None = None,
        mayor_gender: str | None = None,
        mayor_age: float | None = None,
        tenure_ratio: float | None = None,
        is_election_period: int | None = None,
        days_to_election: int | None = None,
        corp_donation_ratio: float | None = None,
        is_weekend_or_holiday: int | None = None,
        prev_casualties: float | None = None,
        prev_agri_loss: float | None = None,
        extra_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Predict typhoon day-off probability and explain Top-3 SHAP driving factors."""
        canon_county = normalize_county(county)
        eff_date = (target_date or date.today().isoformat()).strip()[:10]
        date.fromisoformat(eff_date)  # Validate ISO format

        for name, val in (
            ("forecast_avg_rain_mm", forecast_avg_rain_mm),
            ("forecast_avg_wind_ms", forecast_avg_wind_ms),
            ("forecast_max_gust_ms", forecast_max_gust_ms),
        ):
            if val is None or float(val) < 0:
                raise ValueError(f"{name} must be a non-negative number, got {val!r}")

        c_defaults = self.defaults.get("by_county", {}).get(canon_county, {})
        g_defaults = self.defaults.get("global_medians", {})

        # Resolve max rain if omitted (conservative 1.5x avg rain ratio when user enters only avg)
        if forecast_max_rain_mm is not None:
            eff_max_rain = float(forecast_max_rain_mm)
            max_rain_src = "使用者輸入"
        else:
            eff_max_rain = round(float(forecast_avg_rain_mm) * 1.5, 2)
            max_rain_src = "依預報均雨估算 (×1.5)"

        wx = build_weather_ratios_for_record(
            county=canon_county,
            avg_rain_mm=float(forecast_avg_rain_mm),
            max_rain_mm=eff_max_rain,
            avg_wind_ms=float(forecast_avg_wind_ms),
            max_gust_ms=float(forecast_max_gust_ms),
            as_of_date=eff_date,
            thresholds_cfg=self.thresholds_cfg,
        )

        # Auto-derive election cycle & weekend/holiday from target date
        auto_is_elec, auto_days_elec = compute_election_features(
            eff_date, self.pipeline_cfg["election_dates"]
        )
        auto_weekend = self._infer_weekend_or_holiday(eff_date)

        # Resolve every candidate feature + record source provenance
        resolved: dict[str, float] = {}
        provenance: dict[str, str] = {}

        def _set_feature(feat: str, val: float | None, source: str) -> None:
            if val is not None and not pd.isna(val):
                resolved[feat] = float(val)
                provenance[feat] = source
            elif feat in c_defaults and c_defaults[feat] is not None:
                resolved[feat] = float(c_defaults[feat])
                provenance[feat] = f"{canon_county}現任預設"
            elif feat in g_defaults and g_defaults[feat] is not None:
                resolved[feat] = float(g_defaults[feat])
                provenance[feat] = "全台歷史中位數預設"
            else:
                resolved[feat] = float("nan")
                provenance[feat] = "模型中位數補值"

        _set_feature("avg_rain_ratio", wx["avg_rain_ratio"], "使用者輸入")
        _set_feature("max_rain_ratio", wx["max_rain_ratio"], max_rain_src)
        _set_feature("avg_wind_ratio", wx["avg_wind_ratio"], "使用者輸入")
        _set_feature("max_gust_ratio", wx["max_gust_ratio"], "使用者輸入")

        # Political & mayor overrides
        if mayor_party is not None and str(mayor_party).strip():
            party_clean = str(mayor_party).strip()
            _set_feature("is_kmt", 1.0 if party_clean == "中國國民黨" else 0.0, f"使用者輸入 ({party_clean})")
        else:
            default_party = c_defaults.get("mayor_party", "")
            src = f"{canon_county}現任預設 ({default_party})" if default_party else f"{canon_county}現任預設"
            _set_feature("is_kmt", c_defaults.get("is_kmt"), src)

        if mayor_gender is not None and str(mayor_gender).strip():
            g_clean = str(mayor_gender).strip().upper()
            is_f = 1.0 if g_clean in ("F", "女", "FEMALE") else 0.0
            _set_feature("mayor_gender_female", is_f, f"使用者輸入 ({'女' if is_f == 1.0 else '男'})")
        else:
            _set_feature("mayor_gender_female", c_defaults.get("mayor_gender_female"), f"{canon_county}現任預設")

        _set_feature("mayor_age", mayor_age, "使用者輸入")
        _set_feature("tenure_ratio", tenure_ratio, "使用者輸入")
        _set_feature(
            "is_election_period",
            float(is_election_period) if is_election_period is not None else float(auto_is_elec),
            "使用者輸入" if is_election_period is not None else "依預測日期自動推算",
        )
        _set_feature(
            "days_to_election",
            float(days_to_election) if days_to_election is not None else float(auto_days_elec),
            "使用者輸入" if days_to_election is not None else "依預測日期自動推算",
        )
        _set_feature("corp_donation_ratio", corp_donation_ratio, "使用者輸入")
        _set_feature(
            "is_weekend_or_holiday",
            float(is_weekend_or_holiday) if is_weekend_or_holiday is not None else float(auto_weekend),
            "使用者輸入" if is_weekend_or_holiday is not None else "依預測日期自動推算",
        )
        # Macro-region controls (Northern Taiwan = reference baseline)
        region_flags = compute_region_controls(canon_county, self.thresholds_cfg)
        region_zh = str(self.thresholds_cfg["counties"].get(canon_county, {}).get("region", "北部"))
        for r_col, r_val in region_flags.items():
            _set_feature(r_col, r_val, f"{canon_county}分區 ({region_zh})")

        _set_feature("prev_casualties", prev_casualties, "使用者輸入")
        _set_feature("prev_agri_loss", prev_agri_loss, "使用者輸入")

        if extra_overrides:
            for k, v in extra_overrides.items():
                _set_feature(k, v, "使用者輸入")

        # Assemble exact feature vector in trained column order
        row_dict = {f: resolved.get(f, g_defaults.get(f, np.nan)) for f in self.active_features}
        X_one = pd.DataFrame([row_dict], columns=self.active_features)

        xgb_prob = float(self.xgb_pipe.predict_proba(X_one)[0, 1])
        logit_prob = float(self.logit_pipe.predict_proba(X_one)[0, 1])

        # Individual TreeSHAP explanation
        X_imp = pd.DataFrame(
            self._xgb_imputer.transform(X_one), columns=self.active_features
        )
        raw_shap = self._explainer.shap_values(X_imp)
        shap_arr = raw_shap[1] if isinstance(raw_shap, list) else np.asarray(raw_shap)
        if shap_arr.ndim == 3:
            shap_vec = shap_arr[0, :, 1]
        elif shap_arr.ndim == 2:
            shap_vec = shap_arr[0]
        else:
            shap_vec = shap_arr

        factor_rows: list[dict[str, Any]] = []
        total_abs = float(np.sum(np.abs(shap_vec))) or 1.0
        for feat, val_imputed, sv in zip(
            self.active_features, X_imp.iloc[0].tolist(), shap_vec.tolist()
        ):
            direction = "推高放假機率" if sv >= 0 else "降低放假機率"
            factor_rows.append(
                {
                    "feature": feat,
                    "label_zh": FEATURE_LABELS_ZH.get(feat, feat),
                    "value": round(float(val_imputed), 2),
                    "shap_value": round(float(sv), 4),
                    "abs_share_pct": round((abs(float(sv)) / total_abs) * 100.0, 1),
                    "direction": direction,
                    "source": provenance.get(feat, "預設"),
                }
            )
        factor_rows.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        # Calibrated risk tier interpretation (aligned with ~22.9% historical base rate)
        if xgb_prob >= 0.60:
            tier = "高機率停班停課"
            tier_level = "high"
        elif xgb_prob >= 0.30:
            tier = "邊緣拉鋸區間（取決最新預報與首長裁量）"
            tier_level = "medium"
        else:
            tier = "偏低機率（傾向正常上班上課）"
            tier_level = "low"

        return {
            "county": canon_county,
            "date": eff_date,
            "xgb_probability": round(xgb_prob, 4),
            "xgb_probability_pct": round(xgb_prob * 100.0, 1),
            "logistic_probability": round(logit_prob, 4),
            "logistic_probability_pct": round(logit_prob * 100.0, 1),
            "recommendation": tier,
            "risk_level": tier_level,
            "statutory_summary": {
                "effective_rain_threshold_mm": wx["effective_rain_threshold_mm"],
                "avg_rain_ratio_pct": round(wx["avg_rain_ratio"], 1),
                "max_rain_ratio_pct": round(wx["max_rain_ratio"], 1),
                "avg_wind_ratio_pct": round(wx["avg_wind_ratio"], 1),
                "max_gust_ratio_pct": round(wx["max_gust_ratio"], 1),
                "meets_any_legal_std": bool(wx["meets_any_legal_std"] >= 1.0),
            },
            "top_3_factors": factor_rows[:3],
            "all_factors": factor_rows,
            "disclaimer": (
                "本系統以歷史實際觀測與決策資料訓練，推論時輸入決策當下預報風雨值，"
                "輸出結果供資料科學分析參考；實際是否停班停課仍以各縣市政府與行政院人事行政總處公告為準。"
            ),
        }

    def get_model_insights(self) -> dict[str, Any]:
        """Return global SHAP weights, Logistic Exp(B) tables, and CV metrics for UI."""
        logit_csv = self.reports_dir / "logistic_weights.csv"
        logit_by_model: dict[str, list[dict[str, Any]]] = {}
        if logit_csv.exists():
            ldf = pd.read_csv(logit_csv).replace({np.nan: None})
            for model_name, grp in ldf.groupby("model", sort=False):
                logit_by_model[str(model_name)] = grp.to_dict(orient="records")

        return {
            "training_scope": {
                "n_samples": self.metadata["n_samples"],
                "n_positive": self.metadata["n_positive"],
                "n_negative": self.metadata["n_negative"],
                "positive_rate_pct": round(self.metadata["positive_rate"] * 100.0, 1),
                "n_counties": len(self.metadata["counties_trained"]),
                "date_range": self.metadata["date_range"],
                "active_feature_count": len(self.metadata["active_features"]),
                "excluded_features": self.metadata.get("excluded_features", {}),
            },
            "metrics": {
                "xgboost_cv": self.metadata["xgboost_cv"],
                "logistic_sklearn_cv": self.metadata["logistic_sklearn_cv"],
                "logistic_statsmodels": self.metadata["logistic_statsmodels"],
            },
            "shap_global_weights": self.metadata.get("shap_top_features", []),
            "logistic_weights_by_model": logit_by_model,
            "vif_table": self.metadata.get("vif_table", []),
            "weather_curves_data": self.metadata.get("weather_curves_data", {}),
            "calibration_bins": self.metadata.get("xgboost_cv", {})
            .get("typhoon_group_kfold", {})
            .get("calibration_bins", []),
            "figures": {
                "shap_bar": "/figures/shap_importance_bar.png",
                "shap_beeswarm": "/figures/shap_summary_beeswarm.png",
                "weather_curves": "/figures/weather_probability_curves.png",
            },
        }

    def _load_history_df(self) -> pd.DataFrame:
        if self._history_df is None:
            with self._history_lock:
                if self._history_df is None:
                    if not self._history_path.exists():
                        self._history_df = pd.DataFrame()
                    else:
                        self._history_df = pd.read_csv(
                            self._history_path, dtype={"date": str, "typhoon_id": str}
                        )
        return self._history_df

    def list_historical_typhoons(self) -> list[dict[str, Any]]:
        """List real historical land-warning typhoons (2018-2025) for interactive map replay."""
        df = self._load_history_df()
        if df.empty:
            return []
        items: list[dict[str, Any]] = []
        for tid, grp in df.groupby("typhoon_id", sort=False):
            dates = sorted(grp["date"].unique().tolist())
            day_counts = grp.groupby("date")["is_holiday"].sum()
            peak_date = str(day_counts.idxmax())
            peak_holidays = int(day_counts.max())
            total_county_holidays = int(grp["is_holiday"].sum())
            items.append(
                {
                    "typhoon_id": str(tid),
                    "typhoon_name": str(grp["typhoon_name"].iloc[0]),
                    "typhoon_name_en": str(grp["typhoon_name_en"].iloc[0]) if "typhoon_name_en" in grp.columns else "",
                    "intensity": str(grp["intensity"].iloc[0]) if "intensity" in grp.columns else "",
                    "year": int(str(dates[0])[:4]),
                    "dates": dates,
                    "peak_date": peak_date,
                    "peak_holidays": peak_holidays,
                    "total_county_holidays": total_county_holidays,
                }
            )
        items.sort(key=lambda x: (x["peak_date"], x["typhoon_id"]), reverse=True)
        return items

    def get_typhoon_replay(self, typhoon_id: str, *, obs_date: str | None = None) -> dict[str, Any]:
        """Return 22-county actual observations, DGPA announcements, and model probabilities for a real typhoon day."""
        df = self._load_history_df()
        if df.empty:
            raise ValueError("Historical dataset is not available.")
        sub = df[df["typhoon_id"].astype(str) == str(typhoon_id)].copy()
        if sub.empty:
            raise ValueError(f"Unknown typhoon_id: {typhoon_id}")

        dates = sorted(sub["date"].unique().tolist())
        if obs_date and obs_date in dates:
            target_d = obs_date
        else:
            day_counts = sub.groupby("date")["is_holiday"].sum()
            target_d = str(day_counts.idxmax())

        day_df = sub[sub["date"] == target_d].copy()
        X_day = day_df.reindex(columns=self.active_features).astype(float)
        xgb_probs = self.xgb_pipe.predict_proba(X_day)[:, 1]
        logit_probs = self.logit_pipe.predict_proba(X_day)[:, 1]

        counties_out: list[dict[str, Any]] = []
        for (_, row), xp, lp in zip(day_df.iterrows(), xgb_probs.tolist(), logit_probs.tolist()):
            counties_out.append(
                {
                    "county": str(row["county"]),
                    "actual_holiday": int(row["is_holiday"]),
                    "xgb_probability_pct": round(float(xp) * 100.0, 1),
                    "logistic_probability_pct": round(float(lp) * 100.0, 1),
                    "avg_rain_mm": round(float(row["avg_rain_mm"]), 1) if pd.notna(row["avg_rain_mm"]) else 0.0,
                    "avg_wind_ms": round(float(row["avg_wind_ms"]), 1) if pd.notna(row["avg_wind_ms"]) else 0.0,
                    "max_gust_ms": round(float(row["max_gust_ms"]), 1) if pd.notna(row["max_gust_ms"]) else 0.0,
                    "avg_rain_ratio_pct": round(float(row["avg_rain_ratio"]), 1) if pd.notna(row["avg_rain_ratio"]) else 0.0,
                    "avg_wind_ratio_pct": round(float(row["avg_wind_ratio"]), 1) if pd.notna(row["avg_wind_ratio"]) else 0.0,
                    "max_gust_ratio_pct": round(float(row["max_gust_ratio"]), 1) if pd.notna(row["max_gust_ratio"]) else 0.0,
                    "meets_any_legal_std": bool(row.get("meets_any_legal_std", 0) >= 1),
                    "mayor_name": str(row.get("mayor_name", "")),
                    "mayor_party": str(row.get("mayor_party", "")),
                    "raw_announcement": str(row.get("raw_announcement", "")) if pd.notna(row.get("raw_announcement")) else "",
                }
            )

        return {
            "typhoon_id": str(typhoon_id),
            "typhoon_name": str(day_df["typhoon_name"].iloc[0]),
            "typhoon_name_en": str(day_df["typhoon_name_en"].iloc[0]) if "typhoon_name_en" in day_df.columns else "",
            "intensity": str(day_df["intensity"].iloc[0]) if "intensity" in day_df.columns else "",
            "date": target_d,
            "available_dates": dates,
            "n_actual_holidays": int(day_df["is_holiday"].sum()),
            "counties": counties_out,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict Taiwan typhoon day-off probability with SHAP factor breakdown."
    )
    # Required core inputs
    parser.add_argument("--county", required=True, help="縣市名稱（例如：臺南市、臺北市、南投縣）")
    parser.add_argument("--avg-rain", type=float, required=True, help="預報 24 小時平均降雨量 (mm)")
    parser.add_argument("--avg-wind", type=float, required=True, help="預報平均風速 (m/s，7級風=13.9)")
    parser.add_argument("--max-gust", type=float, required=True, help="預報最大陣風 (m/s，10級風=24.5)")

    # Optional overrides (auto-filled from county defaults / target date when omitted)
    parser.add_argument("--date", default=None, help="預測日期 YYYY-MM-DD（預設今日）")
    parser.add_argument("--max-rain", type=float, default=None, help="預報最大降雨量 (mm，選填)")
    parser.add_argument("--party", default=None, help="首長政黨（選填，如 中國國民黨/民主進步黨/台灣民眾黨/無黨籍）")
    parser.add_argument("--gender", default=None, help="首長性別 M/F（選填）")
    parser.add_argument("--age", type=float, default=None, help="首長年齡（選填）")
    parser.add_argument("--tenure-ratio", type=float, default=None, help="現任經歷比率 0-100（選填）")
    parser.add_argument("--corp-donation-ratio", type=float, default=None, help="企業政治獻金比率 0-100（選填）")
    parser.add_argument("--weekend", type=int, choices=[0, 1], default=None, help="是否例假日 0/1（選填）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式輸出完整結果")
    args = parser.parse_args(argv)

    predictor = TyphoonDayOffPredictor()
    result = predictor.predict(
        county=args.county,
        forecast_avg_rain_mm=args.avg_rain,
        forecast_avg_wind_ms=args.avg_wind,
        forecast_max_gust_ms=args.max_gust,
        target_date=args.date,
        forecast_max_rain_mm=args.max_rain,
        mayor_party=args.party,
        mayor_gender=args.gender,
        mayor_age=args.age,
        tenure_ratio=args.tenure_ratio,
        corp_donation_ratio=args.corp_donation_ratio,
        is_weekend_or_holiday=args.weekend,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    stat = result["statutory_summary"]
    print("=" * 68)
    print(f"【颱風假機率預測】{result['county']} ({result['date']})")
    print("=" * 68)
    print(f"  XGBoost 預測放假機率  : {result['xgb_probability_pct']:5.1f}%  [{result['recommendation']}]")
    print(f"  Logistic 基準放假機率 : {result['logistic_probability_pct']:5.1f}%")
    print(
        f"  法定風雨基準檢核      : {'已達至少一項法定標準' if stat['meets_any_legal_std'] else '尚未達法定標準'} "
        f"(均雨 {stat['avg_rain_ratio_pct']}% | 均風 {stat['avg_wind_ratio_pct']}% | 陣風 {stat['max_gust_ratio_pct']}%)"
    )
    print("-" * 68)
    print("  前三大關鍵影響因子 (TreeSHAP 個別貢獻拆解)：")
    for rank, item in enumerate(result["top_3_factors"], start=1):
        sign = "+" if item["shap_value"] >= 0 else ""
        print(
            f"    {rank}. {item['label_zh']} = {item['value']} "
            f"-> SHAP {sign}{item['shap_value']:.4f} ({item['direction']}，佔比 {item['abs_share_pct']}%) [{item['source']}]"
        )
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
