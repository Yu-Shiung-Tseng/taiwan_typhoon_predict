---
name: 台灣各縣市颱風假決策分析與預測系統
description: Strict Swiss / Taiwanese Editorial Design system — open unboxed layout, asymmetric grid, high-tension typography, 1 primary + 1 accent + neutrals, zero cards or decorative icons.
colors:
  ink-primary: "#111820"
  ink-hover: "#24303D"
  accent-vermilion: "#C83226"
  canvas-white: "#FFFFFF"
  neutral-track: "#F2F4F6"
  rule-hairline: "#D8DDE3"
  rule-strong: "#8E98A4"
  ink-secondary: "#454F59"
  ink-muted: "#596470"
typography:
  hero-figure:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "4.5rem"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "-0.04em"
    fontFeature: "\"tnum\" 1"
  hero-figure-mobile:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "3.25rem"
    fontWeight: 700
    lineHeight: 1.02
    letterSpacing: "-0.03em"
    fontFeature: "\"tnum\" 1"
  kpi-lead:
    fontFamily: "\"IBM Plex Mono\", \"Noto Sans TC\", monospace"
    fontSize: "2.75rem"
    fontWeight: 700
    lineHeight: 1.05
    letterSpacing: "-0.03em"
    fontFeature: "\"tnum\" 1"
  display:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "2rem"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.025em"
  display-mobile:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "1.5rem"
    fontWeight: 700
    lineHeight: 1.3
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "1.25rem"
    fontWeight: 700
    lineHeight: 1.35
    letterSpacing: "-0.015em"
  title:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "1rem"
    fontWeight: 700
    lineHeight: 1.4
  body:
    fontFamily: "\"Noto Sans TC\", \"PingFang TC\", \"Microsoft JhengHei\", sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 400
    lineHeight: 1.65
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
spacing:
  xs: "8px"
  sm: "16px"
  md: "24px"
  lg: "40px"
  xl: "56px"
components:
  button-primary:
    backgroundColor: "{colors.ink-primary}"
    textColor: "{colors.canvas-white}"
    rounded: "{rounded.none}"
    padding: "13px 24px"
  button-primary-hover:
    backgroundColor: "{colors.ink-hover}"
    textColor: "{colors.canvas-white}"
  input-underline:
    backgroundColor: "{colors.canvas-white}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.none}"
    padding: "10px 0px"
  nav-bar:
    backgroundColor: "{colors.canvas-white}"
    textColor: "{colors.ink-primary}"
    padding: "18px 24px"
---

# Design System: 台灣各縣市颱風假決策分析與預測系統

## Overview

**Creative North Star: "Editorial Meteorological Dispatch"**

This interface applies strict international editorial design principles to a civic prediction utility. Every card box, rounded rectangle container, drop shadow, pill badge, decorative icon, and extraneous status color is stripped away. The entire viewport operates as an open, full-bleed white publication sheet (`#FFFFFF`) structured exclusively by deliberate negative space, asymmetric column proportions, high-tension typographic scale, shared baseline alignment, and crisp `1px` / `2px` architectural hairline rules.

Each surface follows an independent narrative layout matched to its job: the Forecast Calculator (`機率試算`) pairs a compact `360px` control ledger asymmetrically against an expansive verdict stage led by a `4.5rem` tabular probability figure and the `100%` Statutory Threshold Ruler; the Decision Weights report (`影響權重`) uses an editorial magazine flow with an asymmetric lead metric band followed by `4fr / 8fr` commentary-and-data spreads.

**Key Characteristics:**
- Completely open, unboxed layout (`border-radius: 0px` everywhere, zero cards, zero shadows, zero side-accent bars).
- Strictly restrained palette: one primary ink (`#111820`), one alert accent (`#C83226`), and neutral grays on pure white (`#FFFFFF`).
- Strictly two font families (`Noto Sans TC` + `IBM Plex Mono`) with bold scale tension (`4.5rem` → `2rem` → `1.25rem` → `0.9375rem` → `0.75rem`).
- Zero decorative icons, zero gradients, zero glow/glass effects, and zero capsule pill badges — every graphic stroke encodes quantitative meaning.

## Colors

One primary ink, one vermilion alert accent, and neutral grays — nothing else.

### Primary
- **Ink Primary** (`#111820`): Headings, primary actions, active navigation text, meteorological data bars, and bold structural rules. Hover shifts to **Ink Hover** (`#24303D`).

### Secondary
- **Accent Vermilion** (`#C83226`): Single high-contrast accent (`5.3:1` on white) reserved strictly for high day-off probability (`≥ 70%`), exceeded statutory thresholds (`≥ 100%`), positive SHAP push-upward factors, political decision-weight highlights, active tab/filter underlines, and validation errors.

### Neutral
- **Canvas White** (`#FFFFFF`): Full-bleed open page ground.
- **Neutral Track** (`#F2F4F6`): Subtle progress-bar tracks and table row hover tint.
- **Rule Hairline** (`#D8DDE3`): Secondary section dividers, table row lines, and vertical column rule.
- **Rule Strong** (`#8E98A4`): Input bottom rules and low-probability progress bar fill.
- **Ink Secondary** (`#454F59`): Supporting prose, county metadata, and low-probability verdict text (`8.2:1` on white).
- **Ink Muted** (`#596470`): Captions, footnotes, placeholders, and table column headers (`6.0:1` on white — guaranteed WCAG AA).

### Named Rules
**The Two-Color Discipline Rule.** Only Deep Ink (`#111820`) and Alert Vermilion (`#C83226`) carry visual emphasis; neutrals handle every background, divider, and quiet caption. Never introduce green, amber, blue, or pastel washes to differentiate modules.

**The Zero-Decoration Rule.** Every line, bar, or color shift must communicate quantitative or structural state; decorative icons, tinted tags, and ornamental borders are banned.

## Typography

**UI & Editorial Font:** `Noto Sans TC` (fallback `"PingFang TC", "Microsoft JhengHei", sans-serif`)
**Data & Measurement Font:** `IBM Plex Mono` (fallback `ui-monospace, SFMono-Regular, monospace`)

**Character:** Crisp Traditional Chinese editorial sans paired with tabular monospace strictly for quantitative readouts (probabilities, rainfall/wind ratios, SHAP values, `Exp(B)`, `p-value`), creating strong editorial size contrast without font proliferation.

### Hierarchy
- **Hero Figure** (700, `4.5rem` desktop / `3.25rem` mobile, line-height `1`, tracking `-0.04em`): Primary day-off probability readout.
- **KPI Lead** (700, `2.75rem`, line-height `1.05`): Flagship model ROC-AUC headline metric on the Weights view.
- **Display** (700, `2rem` desktop / `1.5rem` mobile, line-height `1.25`): Page lead headline (`h1`).
- **Headline** (700, `1.25rem`, line-height `1.35`): Major editorial section titles (`h2`).
- **Title** (700, `1rem`, line-height `1.4`): Masthead name, verdict callout, and sub-section headings (`h3`).
- **Body** (400, `0.9375rem`, line-height `1.65`): Descriptions, form inputs, and explanatory copy (`max-width: 58ch` for prose).
- **Label** (600, `0.8125rem`, line-height `1.45`): Form labels, inline triggers, disclosures, and table rows.
- **Caption** (600, `0.75rem`, line-height `1.45`, `tabular-nums`): Scale ticks, footnotes, data provenance, and table headers.

## Layout

- **Max editorial measure:** `1120px` centered container with `32px` horizontal margin (`16px` on mobile `< 600px`).
- **Tab 1 (`機率試算`) — Asymmetric `360px / 1fr` workspace (`56px` gap):** Left compact input ledger separated by a single `1px solid #D8DDE3` vertical hairline from the expansive right verdict canvas (`scroll-margin-top: 76px` for smooth mobile jumps).
- **Tab 2 (`影響權重`) — Independent magazine report layout:** Asymmetric `5fr / 7fr` lead metric header followed by two `4fr / 8fr` left-commentary / right-data editorial bands and a hairline-divided chart appendix.

## Elevation & Depth

Completely flat (`box-shadow: none` everywhere). Depth and focus arise solely from whitespace, typographic scale contrast, and hairline rules (`1px` and `2px`). Keyboard focus uses a crisp `2px solid #111820` outline with `2px` offset.

## Shapes

Strict architectural geometry: `border-radius: 0px` across every button, input, track, bar, divider, and figure. Zero rounded rectangles, zero capsule pills.

## Components

### Navigation (Open Masthead)
- Sticky white (`#FFFFFF`) header closed by a sharp `2px solid #111820` rule. Left-aligned brand title and quiet scope note; right-aligned text-only tabs (`機率試算` / `影響權重`) where the active tab carries a `2px solid #C83226` bottom indicator.

### Buttons & Triggers
- **Primary (`預測放假機率`):** Solid `#111820` sharp rectangle (`border-radius: 0px`, `min-height: 48px`), white `700` label; hover `#24303D`.
- **Text Utility (`重設`, `複製試算摘要`):** Transparent background, underlined `#111820` label (`1px` bottom rule), hover turns `#C83226`.
- **Quick Scenarios & Regime Filters:** Inline text triggers along a shared baseline; active item receives bold `#111820` text and a `2px solid #C83226` bottom underline.

### Inputs & Fields
- Open editorial underline inputs (`border: 0; border-bottom: 1px solid #8E98A4; padding: 10px 0; min-height: 44px; background: transparent`), strengthening to `2px solid #111820` bottom rule on focus. Live statutory ratios render inline on the label row as plain tabular text (`#596470` below threshold; `#C83226` bold when `≥ 100%`).

### Signature Component: Statutory Threshold Ruler (法定門檻對照尺)
- Three sharp-edged horizontal bars (24h 平均雨量、平均風速、最大陣風) mapped onto `0%–150%` with a vertical `2px solid #111820` datum tick at `66.67%` (`100% 法定門檻`). Below `100%` fills in `#111820`; at or above `100%` crosses the tick in `#C83226`.

## Do's and Don'ts

### Do:
- **Do** build hierarchy exclusively with negative space, asymmetric column alignment, dramatic font-size contrast, and `1px` / `2px` hairline rules.
- **Do** restrict color strictly to Deep Ink (`#111820`), Alert Vermilion (`#C83226`), and neutrals on `#FFFFFF`.
- **Do** give each page/tab its own narrative layout suited to its information structure.
- **Do** maintain WCAG AA contrast (`≥ 4.5:1`) on every caption, placeholder, table header, and footnote (`#596470` or darker).

### Don't:
- **Don't** use rounded rectangle containers, card grids, nested boxes, drop shadows, or side-border accent cards.
- **Don't** add gradients, glow effects, glassmorphism, capsule pill tags, or decorative icons.
- **Don't** mechanically center layouts or force equal symmetric column splits where asymmetric hierarchy reads clearer.
- **Don't** add extra accent hues or font families beyond the two-font, two-color system.
