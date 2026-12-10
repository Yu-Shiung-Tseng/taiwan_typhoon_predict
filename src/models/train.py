"""Training pipeline for Logistic Regression (interpretability) and XGBoost + SHAP.

Models trained & audited:
  1. Statsmodels Logistic Regression:
     - `model1_weather_only`: Statutory weather ratios only (Chen 2024 Model 1)
     - `model_full_available`: All active non-null, non-constant features (Chen 2024 Model 4/5)
     - `model6_below_legal_std` & `model7_meets_legal_std`: Regime-split models when
       both subsets contain sufficient samples of both classes (Chen 2024 Models 6 & 7)
  2. Sklearn Imbalanced-Aware Logistic Pipeline (StandardScaler + MedianImputer +
     LogisticRegression with class_weight='balanced') for robust probability inference.
  3. XGBoost Classifier (`scale_pos_weight = n_neg / n_pos`) + TreeSHAP explainer
     to capture non-linear thresholds and weather × politics interactions.

Validation strategy:
  - Both StratifiedKFold and Typhoon-Grouped StratifiedGroupKFold (prevents days from
    the same typhoon leaking between train and validation folds!).
  - Reports ROC-AUC, PR-AUC, Precision, Recall, F1-Score, Brier Score, and Accuracy.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.build_features import (
    ALL_MODEL_FEATURES,
    FEATURE_LABELS_ZH,
    WEATHER_RATIO_FEATURES,
    build_inference_defaults,
    summarize_feature_availability,
)
from src.models.evaluate import (
    compute_calibration_summary,
    compute_classification_metrics,
    compute_vif_table,
    compute_weather_curve_series,
    extract_statsmodels_logit_summary,
    plot_shap_beeswarm,
    plot_shap_importance_bar,
    plot_weather_probability_curves,
)
from src.utils.config_loader import get_project_root, load_pipeline_config

logger = logging.getLogger(__name__)


def _fit_statsmodels_logit_safe(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_name: str,
    cluster_groups: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit statsmodels Logit with typhoon-clustered robust SEs when enough storms exist."""
    X_imp = X.astype(float).fillna(X.median(numeric_only=True))
    X_const = sm.add_constant(X_imp, has_constant="add")
    y_arr = y.astype(int).to_numpy()

    logit_model = sm.Logit(y_arr, X_const)
    fit_method = "mle"
    se_type = "standard"
    use_cluster = cluster_groups is not None and int(cluster_groups.nunique()) >= 5
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if use_cluster:
                res = logit_model.fit(
                    disp=False,
                    maxiter=200,
                    cov_type="cluster",
                    cov_kwds={"groups": cluster_groups.astype(str).to_numpy()},
                )
                se_type = "typhoon_clustered"
            else:
                res = logit_model.fit(disp=False, maxiter=200)
        # Check for numerical explosion / non-convergence / NaN SEs
        if not res.mle_retvals.get("converged", False) or np.any(np.isnan(res.bse)) or np.max(np.abs(res.params)) > 25:
            raise ValueError("MLE did not cleanly converge or encountered separation")
    except Exception as exc:
        logger.warning(
            "Standard MLE for %s encountered numerical separation/instability (%s); "
            "falling back to L1-regularized Logit (alpha=0.5).",
            model_name,
            exc,
        )
        fit_method = "l1_regularized_fallback"
        se_type = "l1_penalized"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = logit_model.fit_regularized(method="l1", alpha=0.5, disp=False, maxiter=300)

    return extract_statsmodels_logit_summary(
        res,
        model_name=model_name,
        n_samples=len(y_arr),
        y_true=y_arr,
        fit_method=fit_method,
        se_type=se_type,
    )


def _select_low_collinearity_features(
    X: pd.DataFrame,
    *,
    vif_threshold: float = 5.0,
) -> tuple[list[str], list[str]]:
    """Drop redundant features with VIF >= threshold for statsmodels stability (always keeping weather ratios)."""
    keep = list(X.columns)
    dropped: list[str] = []
    protected = set(WEATHER_RATIO_FEATURES)

    while len(keep) > 2:
        vif_df = compute_vif_table(X[keep].fillna(X[keep].median(numeric_only=True)))
        candidates = vif_df[~vif_df["feature"].isin(protected)].dropna(subset=["vif"])
        if candidates.empty:
            break
        worst = candidates.sort_values("vif", ascending=False).iloc[0]
        if float(worst["vif"]) >= vif_threshold:
            feat_to_drop = str(worst["feature"])
            keep.remove(feat_to_drop)
            dropped.append(feat_to_drop)
        else:
            break

    return keep, dropped


def _build_sklearn_logistic_pipeline() -> Pipeline:
    """Naturally calibrated (unweighted) regularized Logistic pipeline for honest probabilities."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight=None,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def _build_xgb_pipeline(scale_pos_weight: float, n_samples: int) -> Pipeline:
    """Naturally calibrated regularized XGBoost (unweighted log-loss avoids probability inflation)."""
    max_depth = 3
    min_child_weight = 2 if n_samples < 300 else 8
    n_estimators = 80 if n_samples < 300 else 150
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    min_child_weight=min_child_weight,
                    reg_lambda=4.0,
                    scale_pos_weight=1.0,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    *,
    model_builder: Any,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run StratifiedKFold and (if groups available) Typhoon-Grouped StratifiedGroupKFold."""
    y_arr = y.astype(int).to_numpy()
    min_class_count = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
    k_strat = max(2, min(n_splits, min_class_count))

    # 1. StratifiedKFold
    skf = StratifiedKFold(n_splits=k_strat, shuffle=True, random_state=42)
    oof_strat = np.zeros(len(y_arr), dtype=float)
    for tr_idx, va_idx in skf.split(X, y_arr):
        pipe = model_builder(y_arr[tr_idx])
        pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
        oof_strat[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
    results: dict[str, Any] = {
        "stratified_kfold": {
            "n_splits": k_strat,
            **compute_classification_metrics(y_arr, oof_strat),
        }
    }

    # 2. Typhoon-Grouped StratifiedGroupKFold (strict storm-level generalization)
    if groups is not None and groups.nunique() >= 3:
        k_grp = max(2, min(n_splits, int(groups.nunique())))
        sgkf = StratifiedGroupKFold(n_splits=k_grp)
        oof_grp = np.full(len(y_arr), np.nan, dtype=float)
        valid_folds = 0
        for tr_idx, va_idx in sgkf.split(X, y_arr, groups):
            if len(np.unique(y_arr[tr_idx])) < 2:
                continue
            pipe = model_builder(y_arr[tr_idx])
            pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
            oof_grp[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            valid_folds += 1
        valid_mask = ~np.isnan(oof_grp)
        if valid_folds >= 2 and valid_mask.sum() == len(y_arr):
            results["typhoon_group_kfold"] = {
                "n_splits": valid_folds,
                **compute_classification_metrics(y_arr, oof_grp),
                "calibration_bins": compute_calibration_summary(y_arr, oof_grp),
            }

    return results


def train_models(
    features_df: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    include_neighbor_flag: bool = False,
) -> dict[str, Any]:
    """Train interpretable Logistic models and XGBoost + SHAP, saving all artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = features_df.dropna(subset=["is_holiday"]).copy()
    df["is_holiday"] = df["is_holiday"].astype(int)
    if df["is_holiday"].nunique() < 2:
        raise ValueError("Training data must contain both holiday (1) and non-holiday (0) classes.")

    candidates = (
        ALL_MODEL_FEATURES + ("neighbor_holiday_flag",)
        if include_neighbor_flag
        else ALL_MODEL_FEATURES
    )
    active_features, availability_report = summarize_feature_availability(df, candidates)
    if not active_features:
        raise ValueError("No usable features with non-null values and non-zero variance found.")

    weather_active = [c for c in WEATHER_RATIO_FEATURES if c in active_features]
    X_full = df[active_features].astype(float)
    y = df["is_holiday"]
    groups = df["typhoon_id"].astype(str) if "typhoon_id" in df.columns else None

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    scale_pos_weight = round(n_neg / max(n_pos, 1), 4)

    # 1. VIF Multicollinearity Diagnostics
    vif_df = compute_vif_table(X_full.fillna(X_full.median(numeric_only=True)))
    vif_df.to_csv(reports_dir / "feature_vif.csv", index=False, encoding="utf-8-sig")

    # 2. Statsmodels Logistic Regression Suite (Chen 2024 Table 4 replication)
    logit_tables: list[pd.DataFrame] = []
    logit_fit_stats: dict[str, Any] = {}

    if weather_active:
        tbl_m1, stats_m1 = _fit_statsmodels_logit_safe(
            df[weather_active], y, model_name="model1_weather_only", cluster_groups=groups
        )
        logit_tables.append(tbl_m1)
        logit_fit_stats["model1_weather_only"] = stats_m1

    logit_full_feats, dropped_collinear = _select_low_collinearity_features(X_full)
    tbl_full, stats_full = _fit_statsmodels_logit_safe(
        df[logit_full_feats], y, model_name="model_full_available", cluster_groups=groups
    )
    stats_full["dropped_for_collinearity"] = dropped_collinear
    logit_tables.append(tbl_full)
    logit_fit_stats["model_full_available"] = stats_full

    # Regime-split Logistic models (Chen 2024 Model 6 below std vs Model 7 meets std)
    if "meets_any_legal_std" in df.columns:
        for regime_val, regime_name in (
            (0, "model6_below_legal_std"),
            (1, "model7_meets_legal_std"),
        ):
            sub = df[df["meets_any_legal_std"] == regime_val]
            sub_y = sub["is_holiday"]
            sub_groups = sub["typhoon_id"].astype(str) if "typhoon_id" in sub.columns else None
            if len(sub) >= 15 and sub_y.nunique() == 2 and min(sub_y.value_counts()) >= 3:
                sub_active, _ = summarize_feature_availability(sub, tuple(logit_full_feats))
                if sub_active:
                    tbl_sub, stats_sub = _fit_statsmodels_logit_safe(
                        sub[sub_active], sub_y, model_name=regime_name, cluster_groups=sub_groups
                    )
                    logit_tables.append(tbl_sub)
                    logit_fit_stats[regime_name] = stats_sub
            else:
                logit_fit_stats[regime_name] = {
                    "skipped": True,
                    "reason": (
                        f"Insufficient regime sample or single class "
                        f"(n={len(sub)}, pos={int((sub_y == 1).sum())}, neg={int((sub_y == 0).sum())})"
                    ),
                }

    combined_logit_df = pd.concat(logit_tables, ignore_index=True)
    combined_logit_df.to_csv(reports_dir / "logistic_weights.csv", index=False, encoding="utf-8-sig")

    # 3. Sklearn Logistic Regression CV & Final Fit
    logit_cv = _run_cross_validation(
        X_full,
        y,
        groups,
        model_builder=lambda _y_tr: _build_sklearn_logistic_pipeline(),
    )
    final_logit_pipe = _build_sklearn_logistic_pipeline()
    final_logit_pipe.fit(X_full, y)
    joblib.dump(final_logit_pipe, models_dir / "logistic_sklearn.joblib")

    # 4. XGBoost CV & Final Fit (Imbalanced-aware via scale_pos_weight)
    def _xgb_builder(y_tr: np.ndarray) -> Pipeline:
        pos = max(int(np.sum(y_tr == 1)), 1)
        neg = max(int(np.sum(y_tr == 0)), 1)
        return _build_xgb_pipeline(scale_pos_weight=neg / pos, n_samples=len(y_tr))

    xgb_cv = _run_cross_validation(X_full, y, groups, model_builder=_xgb_builder)
    final_xgb_pipe = _build_xgb_pipeline(
        scale_pos_weight=scale_pos_weight, n_samples=len(df)
    )
    final_xgb_pipe.fit(X_full, y)
    joblib.dump(final_xgb_pipe, models_dir / "xgb_model.joblib")

    # 5. SHAP Explainability & Visualizations
    imputer = final_xgb_pipe.named_steps["imputer"]
    xgb_clf = final_xgb_pipe.named_steps["clf"]
    X_imputed = pd.DataFrame(imputer.transform(X_full), columns=active_features, index=X_full.index)

    explainer = shap.TreeExplainer(xgb_clf)
    raw_shap = explainer.shap_values(X_imputed)
    shap_values = raw_shap[1] if isinstance(raw_shap, list) else np.asarray(raw_shap)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    shap_imp_df = plot_shap_importance_bar(
        shap_values, active_features, figures_dir / "shap_importance_bar.png"
    )
    shap_imp_df.to_csv(reports_dir / "shap_feature_importance.csv", index=False, encoding="utf-8-sig")
    plot_shap_beeswarm(shap_values, X_imputed, figures_dir / "shap_summary_beeswarm.png")
    plot_weather_probability_curves(
        final_logit_pipe, X_full, figures_dir / "weather_probability_curves.png"
    )
    weather_curves_data = compute_weather_curve_series(final_logit_pipe, X_full)

    # 6. Export Feature Defaults & Unified Model Metadata (for Phase 4 CLI & Web UI)
    defaults = build_inference_defaults(df)
    (models_dir / "feature_defaults.json").write_text(
        json.dumps(defaults, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metadata: dict[str, Any] = {
        "n_samples": int(len(df)),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_rate": round(n_pos / len(df), 4),
        "scale_pos_weight": 1.0,
        "calibration_note": "Unweighted log-loss (scale_pos_weight=1.0, class_weight=None) for calibrated probabilities.",
        "counties_trained": sorted(df["county"].unique().tolist()),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "active_features": active_features,
        "weather_features": weather_active,
        "feature_labels_zh": {f: FEATURE_LABELS_ZH.get(f, f) for f in active_features},
        "excluded_features": {
            k: v["reason"] for k, v in availability_report.items() if v["status"] != "active"
        },
        "vif_table": vif_df.replace({np.nan: None}).to_dict(orient="records"),
        "logistic_statsmodels": logit_fit_stats,
        "logistic_sklearn_cv": logit_cv,
        "xgboost_cv": xgb_cv,
        "shap_top_features": shap_imp_df.to_dict(orient="records"),
        "weather_curves_data": weather_curves_data,
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (reports_dir / "training_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logger.info(
        "Training complete (%d rows, %d active features). XGB CV ROC-AUC=%s, F1=%s",
        len(df),
        len(active_features),
        xgb_cv["stratified_kfold"].get("roc_auc"),
        xgb_cv["stratified_kfold"].get("f1_score"),
    )
    return metadata


def run_train(
    *,
    features_path: Path | None = None,
    include_neighbor_flag: bool = False,
) -> dict[str, Any]:
    cfg = load_pipeline_config()
    root = get_project_root()
    processed_dir = root / cfg["paths"]["processed_dir"]
    models_dir = root / cfg["paths"]["outputs_models_dir"]
    reports_dir = root / cfg["paths"]["outputs_reports_dir"]
    figures_dir = root / cfg["paths"]["outputs_figures_dir"]

    in_csv = features_path if features_path is not None else processed_dir / "features_dataset.csv"
    if not in_csv.exists():
        raise FileNotFoundError(
            f"Features dataset not found at {in_csv}. "
            "Run `python -m src.features.build_features` first."
        )

    features_df = pd.read_csv(in_csv, dtype={"date": str, "typhoon_id": str})
    return train_models(
        features_df,
        models_dir=models_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        include_neighbor_flag=include_neighbor_flag,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Train Logistic Regression (Exp(B)) and XGBoost + SHAP models."
    )
    parser.add_argument("--features", type=Path, default=None, help="Path to features_dataset.csv")
    parser.add_argument(
        "--include-neighbor-flag",
        action="store_true",
        help="Include neighbor_holiday_flag (only for multi-county linkage scenario)",
    )
    args = parser.parse_args(argv)

    metadata = run_train(
        features_path=args.features,
        include_neighbor_flag=args.include_neighbor_flag,
    )
    print(f"Trained on {metadata['n_samples']} samples ({metadata['n_positive']} holiday / {metadata['n_negative']} non-holiday)")
    print(f"Active features ({len(metadata['active_features'])}): {metadata['active_features']}")
    print("Top SHAP weights:")
    for item in metadata["shap_top_features"][:5]:
        print(f"  - {item['label_zh']} ({item['feature']}): |SHAP|={item['mean_abs_shap']} ({item['weight_share_pct']}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
