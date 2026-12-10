"""Evaluation metrics, statistical tables, VIF diagnostics, and SHAP visualizations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.features.build_features import FEATURE_LABELS_ZH

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


def _configure_cjk_font() -> None:
    """Configure matplotlib to render Traditional Chinese cleanly on Windows/macOS/Linux."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "PingFang TC",
        "Noto Sans CJK TC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def significance_stars(p_value: float) -> str:
    """Return academic significance notation matching Chen (2024 Table 4)."""
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.1:
        return "†"
    return ""


def compute_vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for numeric features to detect collinearity."""
    if X.shape[1] < 2:
        return pd.DataFrame(
            [{"feature": col, "vif": 1.0, "collinearity_warning": False} for col in X.columns]
        )

    X_clean = X.astype(float).copy()
    X_const = sm.add_constant(X_clean, has_constant="add")
    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(X_clean.columns, start=1):
        try:
            vif_val = float(variance_inflation_factor(X_const.values, idx))
        except Exception:
            vif_val = float("nan")
        rows.append(
            {
                "feature": col,
                "label_zh": FEATURE_LABELS_ZH.get(col, col),
                "vif": round(vif_val, 3) if not np.isnan(vif_val) else np.nan,
                "collinearity_warning": bool(not np.isnan(vif_val) and vif_val >= 5.0),
            }
        )
    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalanced-aware classification metrics (ROC-AUC, PR-AUC, Precision, Recall, F1)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    y_pred = (yp >= threshold).astype(int)

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, yp)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(yt, yp)) if has_both_classes else float("nan")

    cm = confusion_matrix(yt, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    # Find F1-optimal threshold across candidate cutoffs
    best_thresh, best_f1 = threshold, float(f1_score(yt, y_pred, zero_division=0))
    for cand in np.linspace(0.15, 0.85, 71):
        cand_f1 = float(f1_score(yt, (yp >= cand).astype(int), zero_division=0))
        if cand_f1 > best_f1:
            best_f1 = cand_f1
            best_thresh = float(cand)

    return {
        "n_samples": int(len(yt)),
        "positive_rate": round(float(yt.mean()), 4) if len(yt) > 0 else 0.0,
        "threshold": round(float(threshold), 3),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
        "precision": round(float(precision_score(yt, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(yt, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "best_f1_threshold": round(best_thresh, 3),
        "best_f1_score": round(best_f1, 4),
    }


def compute_calibration_summary(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 5,
) -> list[dict[str, Any]]:
    """Compute binned probability calibration table (predicted mean vs actual holiday rate)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        cnt = int(mask.sum())
        bins.append(
            {
                "bin_label": f"{int(lo * 100)}–{int(hi * 100)}%",
                "count": cnt,
                "mean_predicted_pct": round(float(yp[mask].mean()) * 100.0, 1) if cnt > 0 else None,
                "actual_holiday_pct": round(float(yt[mask].mean()) * 100.0, 1) if cnt > 0 else None,
            }
        )
    return bins


def compute_weather_curve_series(
    model_pipeline: Any,
    X_ref: pd.DataFrame,
    *,
    n_points: int = 41,
) -> dict[str, Any]:
    """Return structured weather-ratio probability curves for native SVG rendering."""
    wx_cols = [c for c in ("avg_rain_ratio", "avg_wind_ratio", "max_gust_ratio") if c in X_ref.columns]
    baseline = X_ref.median(numeric_only=True)
    # Set binary macro-region & weekend controls to clean baseline (weekday, Northern Taiwan)
    for bcol in ("is_weekend_or_holiday", "region_central", "region_south", "region_east", "region_offshore"):
        if bcol in baseline.index:
            baseline[bcol] = 0.0
    grid = np.linspace(0.0, 160.0, n_points)
    series: dict[str, list[float]] = {}
    for col in wx_cols:
        sim = pd.DataFrame([baseline.to_dict()] * len(grid))[X_ref.columns]
        sim[col] = grid
        probs = model_pipeline.predict_proba(sim)[:, 1] * 100.0
        series[col] = [round(float(v), 2) for v in probs]
    return {
        "x_ratios": [round(float(x), 1) for x in grid],
        "series": series,
    }


def extract_statsmodels_logit_summary(
    result: Any,
    *,
    model_name: str,
    n_samples: int,
    y_true: np.ndarray,
    fit_method: str = "mle",
    se_type: str = "standard",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Chen (2024 Table 4)-style B, S.E., p-value, Exp(B), and goodness-of-fit summary."""
    params = result.params
    bse = result.bse
    pvalues = result.pvalues
    conf = result.conf_int()

    rows: list[dict[str, Any]] = []
    for feat in params.index:
        coef = float(params[feat])
        se = float(bse[feat]) if feat in bse.index else float("nan")
        pval = float(pvalues[feat]) if feat in pvalues.index else float("nan")
        ci_low = float(conf.loc[feat, 0]) if feat in conf.index else float("nan")
        ci_high = float(conf.loc[feat, 1]) if feat in conf.index else float("nan")

        # Clip exponent to avoid overflow on extreme quasi-separated coefficients
        exp_b = float(np.exp(np.clip(coef, -50, 50)))
        exp_ci_low = float(np.exp(np.clip(ci_low, -50, 50))) if not np.isnan(ci_low) else float("nan")
        exp_ci_high = float(np.exp(np.clip(ci_high, -50, 50))) if not np.isnan(ci_high) else float("nan")

        rows.append(
            {
                "model": model_name,
                "feature": str(feat),
                "label_zh": "常數 (Intercept)" if feat == "const" else FEATURE_LABELS_ZH.get(str(feat), str(feat)),
                "B": round(coef, 4),
                "SE": round(se, 4) if not np.isnan(se) else np.nan,
                "p_value": round(pval, 6) if not np.isnan(pval) else np.nan,
                "sig": significance_stars(pval),
                "Exp_B": round(exp_b, 4),
                "Exp_B_CI_low": round(exp_ci_low, 4) if not np.isnan(exp_ci_low) else np.nan,
                "Exp_B_CI_high": round(exp_ci_high, 4) if not np.isnan(exp_ci_high) else np.nan,
            }
        )

    llf = float(getattr(result, "llf", np.nan))
    llnull = float(getattr(result, "llnull", np.nan))
    mcfadden_r2 = float(1.0 - (llf / llnull)) if (not np.isnan(llf) and not np.isnan(llnull) and llnull != 0) else float("nan")
    if not np.isnan(llf) and not np.isnan(llnull) and n_samples > 0:
        cox_snell_r2 = float(1.0 - np.exp((2.0 / n_samples) * (llnull - llf)))
        max_cs = float(1.0 - np.exp((2.0 / n_samples) * llnull))
        nagelkerke_r2 = float(cox_snell_r2 / max_cs) if max_cs > 0 else float("nan")
    else:
        cox_snell_r2 = float("nan")
        nagelkerke_r2 = float("nan")

    y_prob = np.asarray(result.predict(), dtype=float)
    in_sample = compute_classification_metrics(y_true, y_prob)

    fit_stats: dict[str, Any] = {
        "model": model_name,
        "fit_method": fit_method,
        "se_type": se_type,
        "n_samples": int(n_samples),
        "log_likelihood": round(llf, 3) if not np.isnan(llf) else None,
        "neg2_log_likelihood": round(-2.0 * llf, 3) if not np.isnan(llf) else None,
        "mcfadden_r2": round(mcfadden_r2, 4) if not np.isnan(mcfadden_r2) else None,
        "cox_snell_r2": round(cox_snell_r2, 4) if not np.isnan(cox_snell_r2) else None,
        "nagelkerke_r2": round(nagelkerke_r2, 4) if not np.isnan(nagelkerke_r2) else None,
        "aic": round(float(getattr(result, "aic", np.nan)), 3)
        if not np.isnan(getattr(result, "aic", np.nan))
        else None,
        "in_sample_metrics": in_sample,
    }
    return pd.DataFrame(rows), fit_stats


def plot_shap_importance_bar(
    shap_values: np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> pd.DataFrame:
    """Save SHAP global feature importance bar chart and return ranked importance table."""
    _configure_cjk_font()
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    total = float(mean_abs.sum()) if float(mean_abs.sum()) > 0 else 1.0

    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "label_zh": [FEATURE_LABELS_ZH.get(f, f) for f in feature_names],
                "mean_abs_shap": np.round(mean_abs, 5),
                "weight_share_pct": np.round((mean_abs / total) * 100.0, 2),
                "mean_signed_shap": np.round(mean_signed, 5),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    plot_df = imp_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.55 * len(plot_df) + 1.5)))
    colors = ["#d9534f" if v >= 0 else "#337ab7" for v in plot_df["mean_signed_shap"]]
    bars = ax.barh(plot_df["label_zh"], plot_df["mean_abs_shap"], color=colors, alpha=0.88)
    ax.set_xlabel("平均絕對 SHAP 貢獻值 (Mean |SHAP value|, log-odds)")
    ax.set_title("颱風假決策特徵權重拆解 (XGBoost + SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, share in zip(bars, plot_df["weight_share_pct"]):
        w = bar.get_width()
        ax.text(w + 0.01 * max(plot_df["mean_abs_shap"].max(), 0.01), bar.get_y() + bar.get_height() / 2,
                f"{w:.3f} ({share:.1f}%)", va="center", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return imp_df


def plot_shap_beeswarm(
    shap_values: np.ndarray,
    X_display: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save SHAP beeswarm summary plot showing feature direction & non-linear spread."""
    import shap

    _configure_cjk_font()
    renamed = X_display.rename(columns=lambda c: FEATURE_LABELS_ZH.get(c, c))
    plt.figure(figsize=(10, max(4.5, 0.5 * renamed.shape[1] + 1.5)))
    shap.summary_plot(shap_values, renamed, show=False)
    plt.title("XGBoost SHAP 特徵方向與非線性影響分布")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_weather_probability_curves(
    sklearn_logit_pipeline: Any,
    X_ref: pd.DataFrame,
    out_path: Path,
) -> None:
    """Replicate Chen (2024 Figure 4): predicted day-off probability vs statutory weather ratios."""
    _configure_cjk_font()
    wx_cols = [c for c in ("avg_rain_ratio", "max_rain_ratio", "avg_wind_ratio", "max_gust_ratio") if c in X_ref.columns]
    if not wx_cols:
        return

    baseline = X_ref.median(numeric_only=True)
    grid = np.linspace(0, 200, 101)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    styles = {
        "avg_rain_ratio": ("#1f77b4", "-", "平均降雨量比標準"),
        "max_rain_ratio": ("#aec7e8", "--", "最大降雨量比標準"),
        "avg_wind_ratio": ("#2ca02c", "-", "平均風力比標準"),
        "max_gust_ratio": ("#ff7f0e", "-.", "最大陣風比標準"),
    }

    for col in wx_cols:
        sim = pd.DataFrame([baseline.to_dict()] * len(grid))[X_ref.columns]
        sim[col] = grid
        probs = sklearn_logit_pipeline.predict_proba(sim)[:, 1] * 100.0
        color, ls, label = styles[col]
        ax.plot(grid, probs, color=color, linestyle=ls, linewidth=2.2, label=label)

    ax.axvline(100.0, color="#d62728", linestyle=":", linewidth=1.6, label="法定放假標準 (100%)")
    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=1.2, label="同意機率 50% 門檻")
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 100)
    ax.set_xlabel("相對法定基準之比率 (×100)")
    ax.set_ylabel("預測放假機率 (%)")
    ax.set_title("各氣象指標單一變動下之預測放假機率曲線（參照陳智昆 2024 圖 4）")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
