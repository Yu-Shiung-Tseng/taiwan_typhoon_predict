# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary users:** Taiwanese residents checking typhoon day-off odds on the eve of a land warning (mobile-first, quick lookup, immediate comprehension, easy to share in chat/social threads).
- **Secondary users:** Civic-data readers and researchers inspecting how statutory weather thresholds vs. political/electoral factors (party affiliation, mayor profile, election proximity, corporate donations) statistically weigh into county-level day-off decisions.

## Product Purpose

Help visitors immediately estimate the probability that a Taiwan county will announce a typhoon day off (停止上班上課) from forecast wind and rainfall, and clearly explain the top three factors driving that estimate alongside historical nationwide model weights. Success means a mobile visitor can enter or pick a scenario in under 15 seconds, understand the result at a single glance, and optionally explore the transparent statistical backing.

## Positioning

Unlike generic weather apps that only show raw rainfall/wind forecasts, this tool normalizes forecast values against each county's legal day-off threshold (《天然災害停止上班及上課作業辦法》, including county-specific mountain/plain averages) and combines 8 years (2018–2025) of real nationwide CWA multi-station weather observations, DGPA official announcements, CEC mayor records, and Control Yuan political donation filings to separate meteorological factors from political/institutional ones using XGBoost + TreeSHAP and Logistic Regression (`Exp(B)`).

## Operating Context

- **Real usage scene:** Checked primarily on mobile phones the evening before a typhoon makes landfall (around 19:00–22:00 CST before official announcements), or shared across LINE / Threads / social media when comparing neighboring counties.
- **Core ritual:** Pick one of Taiwan's 22 counties → see its statutory rainfall/wind thresholds and incumbent mayor default immediately → enter 3 forecast numbers (or tap a one-click scenario) → read the verdict probability, threshold compliance, and top 3 drivers → optionally copy a plain-text summary or inspect full factor provenance and global model weights.

## Capabilities and Constraints

- **Required inputs (4):** County (`county`), 24h forecast average rainfall (`forecast_avg_rain_mm`), forecast average wind (`forecast_avg_wind_ms`), forecast max gust (`forecast_max_gust_ms`).
- **Optional inputs (collapsed by default):** Forecast date, max rainfall, mayor party, gender, age, tenure ratio, corporate donation ratio, weekend/holiday override. Empty optional fields auto-populate from verified county defaults and real calendar rules.
- **Endpoints & compatibility:** Served by FastAPI (`app/main.py`) with static single-page HTML (`app/static/index.html`), `/api/counties`, `/api/predict`, `/api/model-insights`, and `/figures`. HTML `<title>` must preserve `台灣各縣市颱風假決策分析與預測系統` (verified by `tests/test_predict_and_api.py`).
- **Data integrity rule:** Strictly zero fabricated data in production datasets. Missing historical socio-economic or prior-disaster columns remain honest `NaN` until real official datasets are ingested.
- **Disclaimer:** All probabilities are historical model estimates; official work/school suspension status always follows the Directorate-General of Personnel Administration (行政院人事行政總處).

## Brand Commitments

- **Visual direction (user-confirmed):** Strict Editorial Design (編輯式設計) — open unboxed white publication canvas (`border-radius: 0`), asymmetric column proportions, bold typographic size tension, hairline rules and deliberate negative space, strictly 1 primary ink (`#111820`) + 1 alert accent (`#C83226`) + neutrals, maximum 2 font families (`Noto Sans TC` + `IBM Plex Mono`), zero cards, zero shadows, zero pills, zero decorative icons, and independent narrative layouts per tab while preserving the 4-required-field simplicity.
- **Language:** Traditional Chinese (`zh-Hant`), plain, direct civic tone free of academic jargon on the primary screen.

## Evidence on Hand

- **Real nationwide dataset (`data/processed/merged_dataset.csv`):** 1,474 county-day observations across all 22 counties and 23 land-warning typhoons (2018–2025, 338 holidays / 22.93%).
- **Trained models (`outputs/models/`):** XGBoost (5-fold Stratified ROC-AUC 0.9206, Typhoon-Grouped ROC-AUC 0.8557) + `statsmodels` Logistic Regression (`model_full_available`, `model1_weather_only`, `model6_below_legal_std`, `model7_meets_legal_std`).
- **Generated training charts (`outputs/figures/`):** `shap_bar.png`, `shap_beeswarm.png`, `weather_prob_curves.png` served via `/figures/`.
- **Academic baseline:** Chen (2024)《颱風假決策之研究：影響縣市首長決定停班與停課的因素》（公共行政學報第 66 期, pp. 43–82）.
- **Explicit absences (do not fabricate):** `disaster_history.csv` (prior typhoon casualties/agri loss) and `county_socioecon.csv` (annual county socio-economic indicators) are intentionally unpopulated until real official records are collected.

## Product Principles

1. **Answer in one glance on mobile:** Lead with the probability, plain-language verdict, and statutory threshold status before details.
2. **Progressive disclosure over clutter:** Only the 4 essential fields are visible up front; political overrides, full provenance tables, and statistical charts stay neatly tucked behind explicit disclosures.
3. **Radical transparency of provenance:** Every prediction clearly shows which inputs came from the user, which came from real incumbent county defaults, and how each factor shifted the probability.
4. **Honest meteorology, never decorative hype:** Visual hierarchy communicates signal severity and legal threshold proximity — never generic SaaS ornament or artificial drama.

## Accessibility & Inclusion

- WCAG AA contrast minimum (≥ 4.5:1 for all body, label, caption, table header, footnote, and placeholder text; ≥ 3:1 for large display numerals).
- Mobile-first touch targets (≥ 44px height on interactive controls), visible keyboard focus rings, and tabular numerals (`tabular-nums`) for effortless numeric scanning.
