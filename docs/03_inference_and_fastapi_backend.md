# 系統 3：即時推論引擎與 FastAPI 後端服務（`src/models/predict.py`, `app/main.py`）

> 本文件為「台灣各縣市颱風假決策分析與預測系統」四大子系統之第三篇深度技術規格，詳述推論核心、參數缺省與來源追蹤（Provenance）、歷史重播引擎與 REST API 完整契約。

---

## 1. 系統目標與職責邊界

本子系統負責承接系統 2 產出之模型產物（`outputs/models/*`、`outputs/reports/*`）與系統 1 產出之歷史特徵集（`data/processed/features_dataset.csv`），透過 **Python CLI** 與 **FastAPI REST API** 對外提供三大能力：
1. **即時預報推論與單筆 TreeSHAP 歸因**：接收 4 個必填氣象參數（縣市、預報 24h 平均雨量、平均風速、最大陣風）與最多 10 個選填背景參數，在單次請求內同步輸出 XGBoost 校準機率、Logistic 對照機率、法定門檻檢核、前三大影響因子與全 14 維因子來源追蹤表。
2. **22 縣市基準與模型稽核洞察查詢**：提供各縣市法定雨量基準、現任首長背景、全域 SHAP 權重、4 套群聚標準誤羅吉斯表、VIF 與校準曲線原始數值。
3. **23 場歷史陸警颱風全台重播**：回傳 2018–2025 年任一場陸警颱風單日 22 縣市之 CODiS 實測風雨、人事行政總處真實公告與當日模型推估機率。

---

## 2. 推論與 API 呼叫時序圖

```mermaid
sequenceDiagram
    participant U as 使用者 / 前端 (index.html)
    participant API as FastAPI (app/main.py)
    participant P as TyphoonDayOffPredictor (predict.py)
    participant FS as 磁碟模型與資料檔

    Note over API,FS: 啟動時由 FastAPI lifespan 預熱單例與歷史快取 (具 threading.Lock)
    U->>API: POST /api/predict (JSON Payload)
    API->>API: GZipMiddleware + 安全標頭 Middleware + Pydantic 驗證 (422)
    API->>P: predict(county, rain, wind, gust, ...optional)
    alt 單例尚未建立 (如 TestClient 未觸發 lifespan)
        P->>FS: 載入 xgb_model.joblib / logistic_sklearn.joblib / metadata / defaults / calendar
        P->>P: 預初始化 shap.TreeExplainer(xgb_clf)
    end
    P->>P: normalize_county() + build_weather_ratios_for_record()
    P->>P: 四層參數回退與來源追蹤 (Provenance)
    P->>P: xgb_pipe.predict_proba() + logit_pipe.predict_proba()
    P->>P: TreeExplainer.shap_values(X_imp) 拆解 14 維貢獻
    P-->>API: 回傳機率、風險分級、法定檢核、Top-3 與 all_factors
    API-->>U: HTTP 200 JSON (異常轉 HTTP 400 / 422)
```

---

## 3. 核心推論引擎剖析（`src/models/predict.py`）

### 3.1 `TyphoonDayOffPredictor` 啟動與快取狀態
- **必要產物強制檢查**：建構子檢查 `model_metadata.json`、`feature_defaults.json`、`xgb_model.joblib`、`logistic_sklearn.joblib` 四檔是否齊全，任一缺失立即拋出 `FileNotFoundError` 提示執行 `python -m src.models.train`。
- **TreeExplainer 預初始化**：於 `__init__` 時一次性建立 `self._explainer = shap.TreeExplainer(self._xgb_clf)`，避免每次 API 請求重建樹解釋器結構，使單次推論＋SHAP 拆解維持在毫秒等級。
- **日曆查詢表（`_calendar_map`）**：若 `data/interim/taiwan_calendar.csv` 存在，啟動時預讀為 `dict[str, int]`；對於 2026 年以後日曆表未涵蓋之未來日期，`_infer_weekend_or_holiday()` 自動回退至標準週六／週日判定（`weekday() >= 5`）。
- **歷史資料集執行緒安全快取（`_load_history_df()`）**：`data/processed/features_dataset.csv` 透過雙重檢查鎖（`self._history_lock = threading.Lock()`）安全載入並快取於 `self._history_df`，且於 FastAPI `lifespan` 啟動階段自動預熱，消除首發重播請求之冷啟動延遲與併發重複讀取。

### 3.2 四層選填參數自動補齊與來源追蹤（Provenance Cascade）
在 `predict()` 內透過內部函式 `_set_feature(feat, val, source)` 依序執行以下回退，確保使用者只需輸入 4 個必填欄位即可完成推論，同時完全透明化每個特徵的資料來源：
1. **第 1 層（最高優先）**：使用者顯式輸入（標記 `"使用者輸入"` 或 `"使用者輸入 (政黨/性別)"`）。
2. **第 2 層（日期推算／分區對照）**：
   - `is_election_period`、`days_to_election`、`is_weekend_or_holiday`：未提供時依 `target_date`（預設今日）自動計算並標記 `"依預測日期自動推算"`。
   - `region_central/south/east/offshore`：依 `county_thresholds.yaml` 自動對應並標記 `"{縣市}分區 ({區域})"`。
   - `forecast_max_rain_mm`：未輸入時採 `forecast_avg_rain_mm * 1.5` 保守估算（標記 `"依預報均雨估算 (×1.5)"`，目前僅供 `statutory_summary.max_rain_ratio_pct` 檢核展示，不進入 14 維主模型特徵）。
3. **第 3 層（縣市現任預設）**：讀取 `feature_defaults.json["by_county"][canon_county]`，標記 `"{縣市}現任預設"`（例如臺南市自動帶入黃偉哲、民進黨、年齡、企業獻金比率）。
4. **第 4 層（全域中位數與管線補值）**：若特定縣市欄位仍缺（例如代理首長無政治獻金專戶），先回退 `global_medians`（`"全台歷史中位數預設"`），最後交由 `SimpleImputer(strategy="median")`（`"模型中位數補值"`）。

### 3.3 風險分級門檻（與 22.93% 歷史基準對齊）
- `xgb_prob >= 0.60` → `risk_level: "high"`（`"高機率停班停課"`）
- `0.30 <= xgb_prob < 0.60` → `risk_level: "medium"`（`"邊緣拉鋸區間（取決最新預報與首長裁量）"`）
- `xgb_prob < 0.30` → `risk_level: "low"`（`"偏低機率（傾向正常上班上課）"`）

### 3.4 歷史颱風重播計算（`list_historical_typhoons()` & `get_typhoon_replay()`）
- 依 `typhoon_id` 分組彙整 23 場真實颱風的陸警日期、最高放假縣市數及主高峰日（`peak_date`），依時間降序排列。
- 單日重播時批次抽出該日 22 縣市之 `active_features` 矩陣，單次向量化呼叫 `xgb_pipe.predict_proba(X_day)` 與 `logit_pipe.predict_proba(X_day)`，回傳 22 縣市實測雨量／平地風速／陣風、人事總處實際公告與模型預測機率。

### 3.5 CLI 推論介面
支援獨立於 Web 伺服器執行：
```bash
python -m src.models.predict --county 臺南市 --avg-rain 145 --avg-wind 11.4 --max-gust 26.8
# 支援選填：--date --max-rain --party --gender --age --tenure-ratio --corp-donation-ratio --weekend --json
```

---

## 4. FastAPI 路由架構與 API 契約全表（`app/main.py`）

`app/main.py` 採工廠函式 `create_app(*, predictor=None) -> FastAPI` 設計，方便單元測試注入臨時訓練的 Mock `TyphoonDayOffPredictor` 而無須更動正式模型檔；同時在模組層級暴露 `app = create_app()` 供 `uvicorn app.main:app` 啟動。

### 4.1 靜態資源掛載與所有端點清單

| Method | Path | 用途 | Request 參數／驗證規則 | Response 重點欄位 | 錯誤狀態碼 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/` | 回傳前端單頁應用 `app/static/index.html` | 無；回應附帶 `Cache-Control: no-store, no-cache, must-revalidate` 與 `Pragma: no-cache` | HTML (`FileResponse`) | `404`（檔案不存在） |
| `MOUNT` | `/static/*` | 掛載 `app/static/`（含 `taiwan_map.json` 26.3 KB） | 靜態路徑 | JSON / 靜態資產 | `404` |
| `MOUNT` | `/figures/*` | 掛載 `outputs/figures/`（離線 matplotlib PNG） | 靜態路徑 | PNG 圖檔 | `404` |
| `GET` | `/api/health` | 健康檢查與模型載入摘要 | 無 | `{status: "ok", n_samples: 1474, active_features: [...]}` | `500`（若模型檔缺失） |
| `GET` | `/api/counties` | 列出全台 22 縣市法定基準與現任首長預設 | 無 | `{counties: [{county, region, plain_rain_mm, mountain_rain_mm, effective_rain_threshold_mm, avg_wind_threshold_ms, max_gust_threshold_ms, defaults}]}` | — |
| `GET` | `/api/county-defaults/{county}` | 查詢單一縣市法定基準與預設背景 | Path: `county`（支援「台／臺」與簡稱正規化） | 單一縣市 profile JSON | `400`（無效或歧義縣市名） |
| `POST` | `/api/predict` | 即時試算放假機率與 TreeSHAP 拆解 | JSON Body (`PredictionRequest`，見 4.2) | `{county, date, xgb_probability, xgb_probability_pct, logistic_probability, logistic_probability_pct, recommendation, risk_level, statutory_summary, top_3_factors, all_factors, disclaimer}` | `422`（Pydantic 驗證失敗）、`400`（無效縣市／日期格式） |
| `GET` | `/api/model-insights` | 取得驗證指標、全域 SHAP、4 套 Logit、VIF、校準箱與機率曲線資料 | 無 | `{training_scope, metrics, shap_global_weights, logistic_weights_by_model, vif_table, weather_curves_data, calibration_bins, figures}` | — |
| `GET` | `/api/typhoons` | 列出 23 場歷史陸警颱風清單 | 無 | `{typhoons: [{typhoon_id, typhoon_name, typhoon_name_en, intensity, year, dates, peak_date, peak_holidays, total_county_holidays}]}` | — |
| `GET` | `/api/typhoons/{typhoon_id}` | 取得單場歷史颱風特定日期 22 縣市實測與預測重播 | Path: `typhoon_id`；Query: `obs_date`（選填，預設最高放假日 `peak_date`） | `{typhoon_id, typhoon_name, intensity, date, available_dates, n_actual_holidays, counties: [...]}` | `404`（查無颱風或歷史資料檔不存在） |

### 4.2 `PredictionRequest` Pydantic 驗證邊界（`app/main.py` 第 25–44 行）

| 欄位名稱 | 必填 | 型別與驗證範圍 | 備註 |
| --- | :---: | --- | --- |
| `county` | ✅ | `str` | 進入 `normalize_county()` 驗證必須對應 22 縣市 |
| `forecast_avg_rain_mm` | ✅ | `float`, `0.0 <= x <= 3000.0` | 預報 24 小時平均降雨量 (mm) |
| `forecast_avg_wind_ms` | ✅ | `float`, `0.0 <= x <= 100.0` | 預報平均風速 (m/s) |
| `forecast_max_gust_ms` | ✅ | `float`, `0.0 <= x <= 120.0` | 預報最大陣風 (m/s) |
| `date` | 選填 | `str \| None` (`YYYY-MM-DD`) | 省略時使用伺服器當日日期 |
| `forecast_max_rain_mm` | 選填 | `float \| None`, `0.0 <= x <= 3500.0` | 前端 UI 未暴露此欄（API/CLI 可用） |
| `mayor_party` | 選填 | `str \| None` | 判斷是否等於 `"中國國民黨"` |
| `mayor_gender` | 選填 | `str \| None` (`M`/`F`/`男`/`女`) | 大小寫無關 |
| `mayor_age` | 選填 | `float \| None`, `25.0 <= x <= 100.0` | 首長當下年齡 |
| `tenure_ratio` | 選填 | `float \| None`, `0.0 <= x <= 100.0` | 前端 UI 未暴露此欄（API/CLI 可用） |
| `corp_donation_ratio` | 選填 | `float \| None`, `0.0 <= x <= 100.0` | 企業政治獻金比率 (%) |
| `is_weekend_or_holiday` | 選填 | `int \| None`, `0` 或 `1` | 省略時依日曆自動推算 |
| `is_election_period` | 選填 | `int \| None`, `0` 或 `1` | 前端 UI 未暴露此欄（API/CLI 可用） |
| `days_to_election` | 選填 | `int \| None`, `0 <= x <= 2000` | 已自 14 維訓練特徵移除，保留向後相容 |

---

## 5. 後端工程現況：已實作防護與尚未實作項目

### 5.1 已實作之中介層與併發保護（`app/main.py`、`src/models/predict.py`）
- **啟動預熱（FastAPI `lifespan`）**：伺服器啟動時自動初始化 `TyphoonDayOffPredictor` 單例、預建立 `TreeExplainer` 並預載 `_history_df`，首筆請求零冷啟動延遲。
- **執行緒安全鎖（`threading.Lock`）**：`app/main.py` 的 `_get_predictor()` 與 `predict.py` 的 `_load_history_df()` 皆採雙重檢查鎖定（Double-Checked Locking），避免同步 ThreadPool 高併發重複初始化。
- **回應壓縮（`GZipMiddleware(minimum_size=1000)`）**：自動壓縮 `taiwan_map.json`、`/api/model-insights` 與歷史重播 JSON 回應。
- **基礎 HTTP 安全標頭**：透過 `add_security_headers` HTTP Middleware 統一注入 `X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY` 與 `Referrer-Policy: strict-origin-when-cross-origin`。

### 5.2 尚未實作項目（誠實標註）
以下機制經掃描確認 **⚠️ 目前尚未實作**：
- **身份驗證與授權（Auth / API Key）**：⚠️ 目前尚未實作（公開展示型 API，所有端點開放存取）。
- **速率限制（Rate Limiting，如 `slowapi`）**：⚠️ 目前尚未實作（`/api/predict` 每次請求皆於 CPU 計算 TreeSHAP，若直接對公網開放建議於反向代理層限流）。
- **CORS 中介層（`CORSMiddleware`）**：⚠️ 目前尚未實作（目前為同源部署；若未來前後端分離網域需顯式配置白名單）。
- **CWA 即時預報串接**：`CWAOpenDataClient` 已實作於系統 1，但尚未建立後端路由自動拉取中央氣象署即時預報並預填至推論 API。
