---
name: 台灣各縣市颱風假決策分析與預測系統
description: Taiwanese Maritime Cartography & Interactive Meteorological Workbench — real 22-county Taiwan SVG map, live Beaufort wind/rain sliders, historical typhoon replay, and native SVG calibration & SHAP charts.
colors:
  harbor-navy: "#102A3A"
  harbor-navy-hover: "#0A1C27"
  masthead-sub: "#C5D6E0"
  canvas-white: "#FFFFFF"
  sea-chart: "#DCE6EC"
  sea-graticule: "#B9CBD6"
  land-default: "#F2F4F6"
  land-hover: "#E2E9EE"
  track-neutral: "#E8EEF2"
  rule-hairline: "#CFD8DF"
  rule-strong: "#7A8E9D"
  ink-primary: "#102A3A"
  ink-secondary: "#3D5263"
  ink-muted: "#526675"
  alert-crimson: "#B5231B"
  alert-coral: "#DE6A49"
  alert-wash: "#FCECEB"
  watch-ochre: "#9A4D00"
  watch-fill: "#E5A94E"
  watch-wash: "#FDF4E6"
  safe-teal: "#145E52"
  safe-wash: "#E8F3F0"
typography:
  hero-prob:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "3.5rem"
    fontWeight: 700
    lineHeight: 1.02
    letterSpacing: "-0.03em"
    fontFeature: "\"tnum\" 1"
  hero-prob-mobile:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "2.75rem"
    fontWeight: 700
    lineHeight: 1.04
    letterSpacing: "-0.03em"
    fontFeature: "\"tnum\" 1"
  kpi-lead:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "2.25rem"
    fontWeight: 700
    lineHeight: 1.08
    letterSpacing: "-0.025em"
    fontFeature: "\"tnum\" 1"
  display:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "1.75rem"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "1.1875rem"
    fontWeight: 700
    lineHeight: 1.35
    letterSpacing: "-0.01em"
  title:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 700
    lineHeight: 1.4
  body:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.6
  label:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.45
  caption:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "0.75rem"
    fontWeight: 600
    lineHeight: 1.45
    fontFeature: "\"tnum\" 1"
rounded:
  none: "0px"
  xs: "2px"
  sm: "4px"
spacing:
  xs: "8px"
  sm: "14px"
  md: "20px"
  lg: "32px"
  xl: "48px"
components:
  button-primary:
    backgroundColor: "{colors.harbor-navy}"
    textColor: "{colors.canvas-white}"
    rounded: "{rounded.xs}"
    padding: "11px 18px"
  nav-bar:
    backgroundColor: "{colors.harbor-navy}"
    textColor: "{colors.canvas-white}"
    padding: "12px 24px"
---

# Design System: 台灣各縣市颱風假決策分析與預測系統

## Overview

**Creative North Star: "Taiwanese Maritime Isobar Cartography"**

Built around an interactive 22-county topographic Taiwan SVG map set on a Pacific sea-chart ocean frame (`#DCE6EC`) with real latitude/longitude graticules (`22°N–25°N`, `120°E–122°E`), this workbench replaces generic AI form templates with a living geographic decision tool. Visitors immediately see real historical typhoon outcomes across Taiwan on load, click any county directly on the map, drag Taiwanese-native Beaufort wind-grade and rainfall sliders for live calibrated probability updates, or replay all 23 real land-warning typhoons (2018–2025) day by day.

**Key Characteristics:**
- Domain-specific visual centerpiece: real NLSC/MOI 22-county Taiwan SVG map with offshore insets (`連江縣`, `金門縣`, `澎湖縣`) and Pacific sea-chart graticule.
- Live-first interaction: zero blank empty state; opens immediately with real historical Taiwan data and responsive Beaufort-scale controls.
- Unified native SVG data visualizations (Probability Calibration Reliability Chart, Weather Probability Curves, Statutory Threshold Ruler) matching the exact page typography and palette — zero raw matplotlib PNG paste-ins.
- High-contrast WCAG AA typography (`Noto Sans TC` + `IBM Plex Mono` strictly for measurements) over unboxed hairline-divided white surfaces.

## Colors

### Primary
- **Harbor Navy** (`#102A3A`): Top masthead, active controls, primary headings, and below-threshold meteorological bars. Hover deepens to `#0A1C27`; masthead subtext uses `#C5D6E0`.

### Secondary
- **Alert Crimson** (`#B5231B`, coral step `#DE6A49`, wash `#FCECEB`): High calibrated probability (`≥ 60%`), statutory thresholds exceeded (`≥ 100%`), positive SHAP push-higher indicators, and actual holiday highlights.
- **Watch Ochre** (`#9A4D00`, map fill `#E5A94E`, wash `#FDF4E6`): Borderline probability tier (`30%–59%`).
- **Safe Teal** (`#145E52`, wash `#E8F3F0`): Low probability tier (`< 30%`) and copy-confirmation feedback.

### Neutral
- **Canvas White** (`#FFFFFF`): Main open working ground.
- **Sea Chart** (`#DCE6EC`) & **Sea Graticule** (`#B9CBD6`): Map water backdrop and coordinate grid.
- **Land Default** (`#F2F4F6`) & **Land Hover** (`#E2E9EE`): Uncolored county polygons.
- **Track Neutral** (`#E8EEF2`): Progress tracks and chart baselines.
- **Rule Hairline** (`#CFD8DF`) & **Rule Strong** (`#7A8E9D`): Structural dividers and input rules.
- **Ink Primary** (`#102A3A`), **Ink Secondary** (`#3D5263`), **Ink Muted** (`#526675`): Guaranteed ≥ 6.0:1 AA readability on white.

## Typography

**UI & Editorial Font:** `Noto Sans TC`
**Quantitative Measurement Font:** `IBM Plex Mono` (`tabular-nums`)

### Hierarchy
- **Hero Probability** (`3.5rem` desktop / `2.75rem` mobile, 700): Primary calibrated day-off percentage.
- **KPI Lead** (`2.25rem`, 700): Unseen-typhoon `TyphoonGroupKFold` ROC-AUC headline.
- **Display** (`1.75rem`, 700): View lead headline (`h1`).
- **Headline** (`1.1875rem`, 700): Major section titles (`h2`).
- **Title / Body** (`0.9375rem`, 700 / 400): Sub-headers, form controls, prose.
- **Label** (`0.8125rem`, 600): Field labels, slider tags, table cells.
- **Caption** (`0.75rem`, 600): Map coordinates, statutory ticks, footnotes, table headers.

## Layout

- **Max container width:** `1200px` centered (`24px` desktop gutter, `14px` mobile gutter).
- **Tab 1 (`全台互動圖台`):** Asymmetric `420px / 1fr` cartographic workbench — left interactive Taiwan map canvas with mode/typhoon controls, right live calibrated verdict + Beaufort sliders + Statutory Threshold Ruler + Top-3 SHAP breakdown.
- **Tab 2 (`決策因子與檢驗`):** Independent analytical report — honest Group-CV hero ledger, dual native SVG diagnostic plots (Calibration Reliability + Weather Curves), `4fr / 8fr` SHAP ranking, and Clustered-SE Logistic `Exp(B)` + VIF audit table.

## Elevation & Depth

Flat open layout (`box-shadow: none`). Hierarchy comes from the sea-chart map ground, crisp `1px` hairline dividers, and typographic contrast.

## Shapes

Architectural corners (`0px`, `2px`, `4px`) — zero rounded card containers, zero floating shadows, zero pill soup.

## Do's and Don'ts

### Do:
- **Do** lead immediately with the live interactive Taiwan 22-county map and real historical typhoon data (zero blank empty state).
- **Do** let users adjust wind in familiar Taiwanese Beaufort grades (`3–15 級`) synced to exact `m/s` values.
- **Do** display honest `TyphoonGroupKFold` validation and native SVG calibration curves.

### Don't:
- **Don't** ship generic blank form-left/progress-bar-right AI templates or raw matplotlib PNG screenshots in the primary UI.
- **Don't** use cream/beige backgrounds, decorative icons, or uncalibrated probability scores.
