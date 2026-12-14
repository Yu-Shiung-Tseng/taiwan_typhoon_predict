# 系統 2：特徵工程、雙模型訓練與可解釋性評估系統（`src/features/`, `src/models/train.py`, `src/models/evaluate.py`）

> 本文件為「台灣各縣市颱風假決策分析與預測系統」四大子系統之第二篇深度技術規格，所有公式、超參數、交叉驗證數據、VIF 診斷與 SHAP 權重皆直接對應專案程式碼與 [`outputs/reports/training_summary.json`](../outputs/reports/training_summary.json)。

---

## 1. 系統目標與建模哲學

本子系統同步滿足專案兩大核心需求：
1. **社會科學等級之因果／歸因解釋（Attribution）**：以 `statsmodels` 建構 4 組羅吉斯迴歸模型（純氣象基準、全變項含分區控制、未達法定門檻邊緣情境、已達法定門檻情境），採**颱風群聚穩健標準誤（Typhoon-Clustered Standard Errors）** 修正同場颱風 22 縣市連動造成的誤差相關，輸出係數 $B$、標準誤 $SE$、$p$ 值與勝算比 $\exp(B)$。
2. **機率誠實校準之非線性預測與單筆歸因（Prediction & Explainability）**：以無權重放大（Unweighted Log-Loss）的 `XGBoost` 與 `scikit-learn LogisticRegression` 搭配 **TreeSHAP**，在不扭曲真實先驗機率（22.93%）的前提下捕捉風雨門檻非線性躍升與政治變數交互效應，並以嚴格的 **跨未知颱風分組交叉驗證（`StratifiedGroupKFold`）** 評估真實泛化能力。

---

## 2. 訓練與評估管線流程圖

```mermaid
flowchart LR
    M["merged_dataset.csv\n(1,474 × 38)"] --> FE["src/features/build_features.py\n法定比率轉換 + 選舉/任期/分區衍生"]
    FE --> FD["features_dataset.csv\n(1,474 × 57)"]
    FE --> FA["feature_availability_report.json\n自動過濾全缺值或零變異欄"]

    FD --> TR["src/models/train.py"]
    TR --> VIF["compute_vif_table\n共線性檢定 (門檻 VIF < 5.0)"]
    TR --> SM["Statsmodels Logit × 4 情境\ncov_type='cluster' (依颱風分群)\n含 L1 正則防分離回退"]
    TR --> SKL["Sklearn Logistic Pipeline\nMedianImputer + StandardScaler\n+ LogisticRegression(class_weight=None)"]
    TR --> XGB["XGBoost Pipeline\nMedianImputer + XGBClassifier\n(depth=3, n_est=150, spw=1.0)"]

    SKL --> CV["雙軌 5-Fold 驗證\nStratifiedKFold + TyphoonGroupKFold\n+ 5 區間機率校準檢驗"]
    XGB --> CV
    XGB --> SHAP["shap.TreeExplainer\n全域 |SHAP| 權重與分佈"]

    VIF --> OUT1["outputs/reports/\nfeature_vif.csv\nlogistic_weights.csv\nshap_feature_importance.csv\ntraining_summary.json"]
    SM --> OUT1
    CV --> OUT1
    SHAP --> OUT2["outputs/figures/\nshap_importance_bar.png\nshap_summary_beeswarm.png\nweather_probability_curves.png"]
    SKL --> OUT3["outputs/models/\nlogistic_sklearn.joblib\nxgb_model.joblib\nfeature_defaults.json\nmodel_metadata.json"]
    XGB --> OUT3
```

---

## 3. 特徵工程規格（`src/features/build_features.py`）

### 3.1 訓練／推論共用公式（零公式偏移）
`build_weather_ratios_for_record()` 同時被訓練管線 `build_features.py` 與線上推論引擎 `predict.py` 呼叫，確保相對法定比率轉換 100% 一致：

$$\text{avg\_rain\_ratio} = \frac{\text{avg\_rain\_mm}}{\text{effective\_rain\_threshold\_mm}(\text{county}, \text{date})} \times 100$$

$$\text{avg\_wind\_ratio} = \frac{\text{avg\_wind\_ms}}{13.9} \times 100, \qquad \text{max\_gust\_ratio} = \frac{\text{max\_gust\_ms}}{24.5} \times 100$$

- `effective_rain_threshold_mm` 依縣市與日期查詢 [`configs/county_thresholds.yaml`](../configs/county_thresholds.yaml)（例如南投縣平地 350 / 山區 200 取均值 `275.0 mm`；基隆市於 2026-04-23 前用 `350.0 mm`、2026-04-24 起用 `200.0 mm`）。
- 法定達標旗標：`meets_any_legal_std = 1` 若 `avg_rain_ratio >= 100` 或 `avg_wind_ratio >= 100` 或 `max_gust_ratio >= 100`（供 Regime Split Model 6 vs Model 7 使用）。

### 3.2 政治、任期、選舉與地理分區衍生特徵
- **`is_kmt`**：`mayor_party == "中國國民黨"` 為 `1.0`，其餘（民進黨、民眾黨、無黨籍等）為 `0.0`。
- **`mayor_gender_female`**：`mayor_gender == "F"` 為 `1.0`，`M` 為 `0.0`。
- **`mayor_age`**：`(obs_date - birth_date).days / 365.25`（取小數兩位；缺 `birth_date` 者為 `NaN` 並由管線中位數補值）。
- **`tenure_ratio`**：依陳智昆（2024 Table 2），標準 12 月 25 日就職任期採 `(obs_year - election_year) / term_total_years * 100`；年中補選或代理就職則採精確天數 `(obs_date - term_start_date).days / 365.25 / term_total_years * 100`，並截斷於 `[0, 100]`。
- **`is_election_period`**：`obs_year` 為地方縣市長選舉年或其前一年（如 2017/2018、2021/2022、2025/2026）為 `1`，其餘為 `0`。
- **台灣五大地理分區虛擬變數**（`compute_region_controls()`）：以「北部」（基北北桃竹竹，6 縣市）為基準組，衍生 `region_central`、`region_south`、`region_east`、`region_offshore` 4 個二元控制項，避免把南部常遭西南氣流與強颱正面侵襲的地理效應誤歸因於特定政黨。

### 3.3 活躍特徵、診斷排除項與待補特徵全表

來自實測 [`data/processed/feature_availability_report.json`](../data/processed/feature_availability_report.json)（$N = 1,474$）：

| 特徵群組 | 特徵名稱 | 狀態 | 有效筆數 (覆蓋率) | 實測統計 (均值 ± 標準差 / 範圍) | 納入或排除理由 |
| --- | --- | --- | --- | --- | --- |
| 氣象比率 | `avg_rain_ratio` | **Active** | 1,474 (100%) | 8.70 ± 17.51 `[0.0, 199.2]` | 法定降雨達標核心指標 |
| 氣象比率 | `avg_wind_ratio` | **Active** | 1,474 (100%) | 23.73 ± 18.50 `[2.9, 134.7]` | 7 級平均風達標比率（排除 ≥500m 高山站） |
| 氣象比率 | `max_gust_ratio` | **Active** | 1,474 (100%) | 80.41 ± 39.50 `[19.2, 388.6]` | 10 級陣風達標比率（排除 ≥500m 高山站） |
| 首長政治 | `is_kmt` | **Active** | 1,474 (100%) | 均值 0.619 | 檢驗政黨決策差異 |
| 首長政治 | `mayor_gender_female` | **Active** | 1,474 (100%) | 均值 0.370 | 檢驗性別風險趨避假說 |
| 首長政治 | `mayor_age` | **Active** | 1,461 (99.1%) | 59.21 ± 7.87 `[39.5, 74.6]` | 代理文官 13 筆缺失以中位數補值 |
| 首長政治 | `tenure_ratio` | **Active** | 1,474 (100%) | 48.03 ± 24.32 `[0.0, 100.0]` | 現任任期進度百分比 |
| 首長政治 | `is_election_period` | **Active** | 1,474 (100%) | 均值 0.313 | 選舉前夕政治周期控制 |
| 首長政治 | `corp_donation_ratio` | **Active** | 1,370 (92.9%) | 43.78 ± 17.74 `[0.0, 78.2]` | 2014 屆與代理 104 筆以中位數補值 |
| 地理分區 | `region_central` / `south` / `east` / `offshore` | **Active** (4 欄) | 1,474 (100%) | 0.227 / 0.227 / 0.136 / 0.136 | 控制區域氣候路徑差異（相對北部） |
| 日曆控制 | `is_weekend_or_holiday` | **Active** | 1,474 (100%) | 均值 0.194 | 週末例假日不影響通勤，降低停班課誘因 |
| 診斷保留 | `max_rain_ratio` | **Excluded (Diagnostic)** | 1,474 | 僅留存於 CSV | 與 `avg_rain_ratio` 高度共線（VIF > 5 造成係數變號） |
| 診斷保留 | `days_to_election` | **Excluded (Diagnostic)** | 1,474 | 僅留存於 CSV | 8 年僅 67 個唯一日期，樹模型會藉此死背特定颱風日造成洩漏 |
| 災害記憶 | `prev_casualties`, `prev_agri_loss` | **Excluded (Pending)** | 0 (0%) | — | `all_missing_static_data_pending`（尚未補入真實官方 CSV） |
| 縣市社經 | `dependency_ratio`, `social_increase_rate`, `unemployment_rate`, `service_sector_rate`, `college_edu_rate` | **Excluded (Pending)** | 0 (0%) | — | `all_missing_static_data_pending`（尚未補入真實官方 CSV） |
| 連動選配 | `neighbor_holiday_flag` | **Excluded (Optional)** | 1,340 (90.9%) | 須顯式傳 `--include-neighbor-flag` | 避免同日 22 縣市同步決策之資訊洩漏 |

---

## 4. 模型架構、超參數與防過擬合機制（`src/models/train.py`）

### 4.1 雙模型設定對照
1. **Statsmodels 統計歸因模型（`_fit_statsmodels_logit_safe()`）**：
   - 先經 `_select_low_collinearity_features(..., vif_threshold=5.0)` 迭代剔除高共線非氣象特徵（實測 14 項活躍特徵最大 VIF = **`3.035`**，0 項被剔除）。
   - 若群聚數（`typhoon_id.nunique()`）≥ 5，自動啟用 **`cov_type="cluster", cov_kwds={"groups": cluster_groups}`** 計算颱風群聚穩健標準誤。
   - 若出現準完全分離（Quasi-complete separation）、未收斂或係數爆炸（`|B| > 25`），自動安全降級至 `fit_regularized(method="l1", alpha=0.5)`。
   - 同步訓練 4 套模型：`model1_weather_only`（$N=1,474$）、`model_full_available`（$N=1,474$）、`model6_below_legal_std`（未達法定門檻邊緣情境，$N=1,095$，放假率 11.14%）、`model7_meets_legal_std`（已達法定門檻，$N=379$，放假率 56.99%）。
2. **Sklearn 羅吉斯預測管線（`_build_sklearn_logistic_pipeline()`）**：
   - `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, class_weight=None, max_iter=1000, random_state=42))])`
   - 序列化存於 `outputs/models/logistic_sklearn.joblib`，同時作為線上對照機率與平滑氣象機率曲線之產生器。
3. **XGBoost 主預測模型（`_build_xgb_pipeline()`）**：
   - `Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, min_child_weight=8, reg_lambda=4.0, scale_pos_weight=1.0, eval_metric="logloss", random_state=42, n_jobs=1))])`（當 $N < 300$ 時自動縮減為 `n_estimators=80, min_child_weight=2` 供單元測試與小樣本 MVP）。
   - **機率校準設計註記**：Sklearn Logistic 與 XGBoost 皆明確採用無權重對數損失（`class_weight=None`、`scale_pos_weight=1.0`），以確保預測機率自然貼近歷史 22.93% 先驗放假率，不因過採樣或類別權重膨脹而失真。

---

## 5. 實測驗證績效與可解釋性權重結果（1,474 筆真實樣本）

### 5.1 雙軌交叉驗證比較（`outputs/reports/training_summary.json`）

| 模型 | 驗證策略 | ROC-AUC | PR-AUC | Brier Score | Accuracy | Precision | Recall | F1 (@0.5) | 最佳 F1 (門檻) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost（主模型）** | **`TyphoonGroupKFold` (5-Fold 跨未知颱風)** | **0.8666** | **0.7057** | **0.1126** | 84.67% | 0.7373 | 0.5148 | 0.6063 | 0.6491 (@0.26) |
| XGBoost（主模型） | `StratifiedKFold` (5-Fold 隨機分層) | 0.8935 | 0.7425 | 0.1028 | 85.75% | 0.7481 | 0.5710 | 0.6477 | 0.6890 (@0.32) |
| Sklearn Logistic | `TyphoonGroupKFold` (5-Fold 跨未知颱風) | 0.8518 | 0.7074 | 0.1143 | 84.67% | 0.7500 | 0.4970 | 0.5979 | 0.6379 (@0.32) |
| Sklearn Logistic | `StratifiedKFold` (5-Fold 隨機分層) | 0.8712 | 0.7289 | 0.1086 | 85.48% | 0.7719 | 0.5207 | 0.6219 | 0.6492 (@0.21) |

### 5.2 跨未知颱風 5 區間機率校準檢驗（XGBoost `TyphoonGroupKFold`）

| 預測機率區間 | 樣本數 ($n$) | 模型平均預測機率 | 歷史實際放假比例 | 絕對誤差 |
| --- | ---: | ---: | ---: | ---: |
| `0–20%` | 980 | 6.4% | 7.4% | 1.0% |
| `20–40%` | 196 | 29.0% | 33.7% | 4.7% |
| `40–60%` | 113 | 49.5% | 49.6% | 0.1% |
| `60–80%` | 96 | 69.8% | 66.7% | 3.1% |
| `80–100%` | 89 | 89.6% | 88.8% | 0.8% |

### 5.3 全域決策權重對照：XGBoost TreeSHAP vs. Statsmodels Clustered-SE Logit

| 排名 | 特徵名稱 | 中文名稱 | SHAP 權重佔比 | `mean(\|SHAP\|)` | Logit 全模型 $B$ | 群聚 $SE$ | 群聚 $p$ 值 | 勝算比 $\exp(B)$ | VIF |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `max_gust_ratio` | 最大陣風比標準 (%) | **29.43%** | 0.8904 | +0.0233 | 0.0045 | `<0.001 ***` | 1.0236 | 2.085 |
| 2 | `avg_rain_ratio` | 平均降雨量比標準 (%) | **28.30%** | 0.8561 | +0.0726 | 0.0110 | `<0.001 ***` | 1.0753 | 1.276 |
| 3 | `avg_wind_ratio` | 平均風力比標準 (%) | **8.53%** | 0.2581 | +0.0237 | 0.0075 | `0.002 **` | 1.0240 | 3.000 |
| 4 | `mayor_gender_female` | 女性首長 | **6.30%** | 0.1905 | +0.4744 | 0.2614 | `0.070 †` | 1.6071 | 2.454 |
| 5 | `is_weekend_or_holiday` | 當日是否例假日 | **5.97%** | 0.1806 | -1.0494 | 0.4788 | `0.028 *` | 0.3502 | 1.033 |
| 6 | `corp_donation_ratio` | 企業政治獻金比率 (%) | **5.48%** | 0.1657 | -0.0058 | 0.0050 | `0.242` | 0.9942 | 1.193 |
| 7 | `region_south` | 南部縣市（相對北部） | **4.24%** | 0.1284 | +0.7986 | 0.4535 | `0.078 †` | 2.2224 | 2.172 |
| 8 | `mayor_age` | 首長當下年齡 | **4.20%** | 0.1272 | +0.0231 | 0.0109 | `0.034 *` | 1.0234 | 1.282 |
| 9 | `tenure_ratio` | 現任經歷比率 (%) | **3.67%** | 0.1111 | +0.0101 | 0.0146 | `0.490` | 1.0101 | 3.018 |
| 10 | `is_kmt` | 國民黨籍首長 | **2.20%** | 0.0665 | -0.3744 | 0.1946 | `0.054 †` | 0.6877 | 1.860 |
| 11 | `is_election_period` | 選舉年或其前一年 | **0.94%** | 0.0285 | -0.5681 | 0.8735 | `0.515` | 0.5666 | 3.035 |
| 12 | `region_central` | 中部縣市（相對北部） | **0.35%** | 0.0105 | +0.2646 | 0.3831 | `0.490` | 1.3029 | 2.219 |
| 13 | `region_east` | 東部縣市（相對北部） | **0.30%** | 0.0092 | +0.1769 | 0.4259 | `0.678` | 1.1935 | 2.229 |
| 14 | `region_offshore` | 離島縣市（相對北部） | **0.07%** | 0.0020 | -0.3344 | 0.4737 | `0.480` | 0.7158 | 2.228 |

> **關鍵實證發現**：
> - **三大氣象專業指標合計貢獻 `66.26%` 之 SHAP 總決策權重**，且在全模型中均達統計高度顯著（`p <= 0.002`），證明氣象數據仍是停班停課決策的主導力量。
> - **邊緣情境拆解（`model6_below_legal_std`, $N=1,095$）**：當風雨未達法定標準時，`mayor_gender_female` 呈現高度顯著正向（$\exp(B) = 2.784, p < 0.001$），而 `is_weekend_or_holiday` 顯著壓低放假勝算（$\exp(B) = 0.221, p = 0.009$）。
> - **已達門檻情境（`model7_meets_legal_std`, $N=379$）**：中南部縣市放假勝算顯著高於北部（南部 $\exp(B) = 6.330, p < 0.001$；中部 $\exp(B) = 4.941, p = 0.012$）。

---

## 6. 產出模型檔案與視覺化報表

| 產出路徑 | 格式 | 用途 |
| --- | --- | --- |
| `outputs/models/xgb_model.joblib` | Joblib (Sklearn Pipeline) | 系統 3 主預測與 TreeSHAP 載入物件（165.8 KB） |
| `outputs/models/logistic_sklearn.joblib` | Joblib (Sklearn Pipeline) | 系統 3 基準對照機率載入物件（2.7 KB） |
| `outputs/models/model_metadata.json` | JSON | 模型驗證指標、活躍特徵、SHAP 權重、校準箱與 `weather_curves_data`（41 點 0–160% 曲線） |
| `outputs/models/feature_defaults.json` | JSON | 22 縣市最新現任首長預設與全台歷史中位數預設（供系統 3 選填欄自動補齊） |
| `outputs/reports/logistic_weights.csv` | CSV | 4 套 Statsmodels 模型完整 49 列迴歸係數與信賴區間 |
| `outputs/reports/shap_feature_importance.csv` | CSV | 14 項活躍特徵全域 SHAP 權重排行表 |
| `outputs/reports/feature_vif.csv` | CSV | 14 項活躍特徵 VIF 共線性診斷表 |
| `outputs/reports/training_summary.json` | JSON | 與 `model_metadata.json` 同步之完整訓練摘要報告 |
| `outputs/figures/*.png` | PNG (3 檔) | `shap_importance_bar.png`、`shap_summary_beeswarm.png`、`weather_probability_curves.png`（由 `matplotlib Agg` 離線繪製，透過 `/figures` 掛載；主 Web UI 已改用原生 SVG 繪圖） |
