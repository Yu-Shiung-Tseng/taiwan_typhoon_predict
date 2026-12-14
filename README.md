# 台灣各縣市颱風假決策分析與預測系統（Typhoon Day-Off Predictor）— 完整技術架構與審查文件

> **文件定位**：本文件由首席系統架構師與技術審查官（Tech Lead）視角撰寫，**100% 基於專案實際原始碼、設定檔、資料稽核報表與真實測試執行結果**，零腦補、零虛構；凡程式碼中尚未實作之機制均明確標註 `⚠️ 目前尚未實作`。
>
> **專案性質說明**：本專案為高度模組化之單一儲存庫（Monorepo），由 **4 大解耦子系統**（ETL 資料管線、特徵工程與雙模型訓練、即時推論與 FastAPI 後端、互動海圖原生 SVG 前端）串接運作。除本總覽文件完整涵蓋 9 大技術審查章節外，`docs/` 目錄亦為 4 大子系統各自備有深度規格書：
> - 系統 1：[`docs/01_etl_data_pipeline.md`](docs/01_etl_data_pipeline.md) — 官方真實資料 ETL 與 Schema 治理管線
> - 系統 2：[`docs/02_features_and_ml_modeling.md`](docs/02_features_and_ml_modeling.md) — 特徵工程、雙模型訓練與可解釋性評估系統
> - 系統 3：[`docs/03_inference_and_fastapi_backend.md`](docs/03_inference_and_fastapi_backend.md) — 即時推論引擎與 FastAPI 後端服務
> - 系統 4：[`docs/04_interactive_map_frontend.md`](docs/04_interactive_map_frontend.md) — 台灣 22 縣市互動海圖與原生 SVG 前端系統

---

## 1. 專案總覽與系統架構（Architecture）

### 1.1 四大子系統核心目標與協作關係

本專案旨在透過整合 **2018–2025 年全台 22 縣市、23 場陸上颱風警報、67 個陸警日（共 1,474 筆真實縣市日觀測）** 之官方氣象、人事行政總處停班課公告、縣市首長政治背景與辦公日曆資料，完成兩大核心任務：
1. **決策因子權重分析**：量化並檢定「氣象專業數據」與「首長政治／選舉／地理分區／例假日」對停班停課決策之真實權重與統計顯著性。
2. **即時放假機率預測與歷史重播**：接收決策前夕（如前一晚 20:00）預報風雨參數與選填首長條件，即時輸出校準放假機率與單筆 TreeSHAP 歸因，並支援全台 23 場歷史颱風逐日重播對照。

四大子系統之職責切分、獨立運作與資源共用如下：

| 子系統 | 程式碼邊界 | 核心目標 | 獨立運作能力 | 與其他子系統之串接介面 |
| --- | --- | --- | --- | --- |
| **系統 1：官方資料 ETL 與 Schema 治理管線** | `configs/`, `src/utils/`, `src/etl/` | 爬取、清洗、驗證並合併 CWA、DGPA、CEC、監察院與日曆表，產出零假資料主資料集 | 可獨立以 CLI 批次重跑，具本地磁碟快取 | 產出 `data/processed/merged_dataset.csv` 與 `data/interim/taiwan_calendar.csv` 供系統 2、3 使用 |
| **系統 2：特徵工程、雙模型訓練與評估系統** | `src/features/`, `src/models/train.py`, `src/models/evaluate.py` | 計算相對法定比率、防共線性檢定、訓練群聚標準誤 Logit 與校準 XGBoost + TreeSHAP | 可獨立對既有特徵表重訓並輸出報表／圖表 | 產出 `outputs/models/*.joblib|json`、`outputs/reports/*.csv|json` 與 `features_dataset.csv` 供系統 3 載入 |
| **系統 3：即時推論引擎與 FastAPI 後端服務** | `src/models/predict.py`, `app/main.py` | 載入模型單例、預初始化 TreeExplainer、執行四層預設補值、提供 CLI 與 7 支 REST API | 可透過 `python -m src.models.predict` 脫離前端獨立推論，或啟動 FastAPI API Server | 共用系統 2 的 `build_weather_ratios_for_record()` 公式；對系統 4 提供 JSON API 與靜態資產掛載 |
| **系統 4：台灣 22 縣市互動海圖與原生 SVG 前端** | `app/static/index.html`, `app/static/taiwan_map.json` | 零建置純原生單頁決策工作台，提供海圖點選、蒲福風級滑桿試算、歷史重播與原生 SVG 驗證圖表 | 透過瀏覽器直接向系統 3 同源請求，不依賴 Node.js 建置鏈 | 啟動時平行呼叫 `/api/counties`、`/api/model-insights`、`/api/typhoons` 與 `/static/taiwan_map.json`，互動時呼叫 `/api/predict` |

### 1.2 系統總架構圖（Mermaid）

```mermaid
flowchart TB
    subgraph USER["使用者端 (Browser / Terminal)"]
        B["網頁瀏覽器\n(桌面 / 行動版)"]
        CLI["終端機 CLI\n(src/models/predict.py)"]
    end

    subgraph SYS4["系統 4：原生前端介面 (app/static/)"]
        UI["index.html (2,584 行)\n純 Vanilla JS + CSS + Inline SVG\n互動海圖 / 蒲福滑桿 / 歷史重播 / 驗證圖"]
        MAP["taiwan_map.json (26.3 KB)\n預編譯 22 縣市 evenodd 向量圖"]
    end

    subgraph SYS3["系統 3：推論引擎與 FastAPI 後端"]
        API["app/main.py (FastAPI 0.165)\n7 支 /api/* + / + /static + /figures"]
        PRED["src/models/predict.py\nTyphoonDayOffPredictor 單例\n預初始化 TreeExplainer + 四層預設補值"]
    end

    subgraph STORE["本地分層檔案儲存 (無 RDBMS / 無 Redis)"]
        CFG["configs/*.yaml\n法定門檻 / 鄰縣 / 範圍 / Schema"]
        RAW["data/raw/\nCODiS 5.13GB / TDB / DGPA / 日曆 / 獻金"]
        INT["data/interim/\n陸警 / 測站與縣市氣象 / 停班課 / 日曆 CSV"]
        PROC["data/processed/\nmerged_dataset.csv / features_dataset.csv\n(1,474 列真實樣本)"]
        MOD["outputs/models/ & outputs/reports/\nxgb_model.joblib / logistic_sklearn.joblib\nmodel_metadata.json / feature_defaults.json\nlogistic_weights.csv / feature_vif.csv"]
    end

    subgraph SYS2["系統 2：特徵工程與雙模型訓練 (離線批次)"]
        FE["src/features/build_features.py\n法定風雨比 / 政治任期 / 地理分區"]
        TR["src/models/train.py + evaluate.py\nStatsmodels Clustered-SE Logit × 4\nSklearn Logistic + Calibrated XGBoost\nTreeSHAP + TyphoonGroupKFold"]
    end

    subgraph SYS1["系統 1：官方資料 ETL 與驗證 (離線批次)"]
        ETL["src/etl/*.py (6 支爬蟲與合併腳本)\nsrc/utils/schema_validator.py"]
    end

    subgraph EXT["外部真實資料來源 (無 LLM / 無 Gemini API)"]
        CWA["CWA 颱風資料庫 TDB\nCWA CODiS 測站觀測\n(OpenData 客戶端已寫未串接)"]
        DGPA["行政院人事行政總處 DGPA\n台灣辦公日曆表鏡像"]
        POL["CEC 首長名錄 (73 筆)\n監察院政治獻金鏡像 incomes.csv"]
        GF["Google Fonts CDN\n(Noto Sans TC / IBM Plex Mono)"]
    end

    B <-->|"HTTP / JSON"| API
    B -.->|"字體載入 (離線降級)"| GF
    API --> UI
    API --> MAP
    API --> PRED
    CLI --> PRED
    PRED -->|"唯讀載入"| MOD
    PRED -->|"日曆與歷史重播"| INT
    PRED -->|"歷史重播延遲載入"| PROC
    PRED -->|"共用門檻與公式"| CFG
    PRED -.->|"共用 build_weather_ratios_for_record"| FE

    CWA --> ETL
    DGPA --> ETL
    POL --> ETL
    ETL --> RAW --> INT --> PROC
    CFG --> ETL
    PROC --> FE --> TR --> MOD
```

---

## 2. 技術棧總覽（Tech Stack）

經掃描 [`requirements.txt`](requirements.txt)、[`pyproject.toml`](pyproject.toml) 與 `.venv` 實際執行環境確認，專案全部依賴與選型理由如下：

| 層級 | 技術／套件 | `requirements.txt` 宣告 | `.venv` 實測版本 | 選型理由 |
| --- | --- | --- | --- | --- |
| **程式語言** | Python | `>=3.11` (`pyproject.toml`) | `3.13.7` | 同時覆蓋資料科學 ETL、統計檢定、梯度提升樹與 Web API，消除跨語言維護成本 |
| **後端 Web 框架** | FastAPI + Uvicorn + Pydantic | `fastapi>=0.115.0`, `uvicorn>=0.30.0` | `0.165.0` / `0.54.0` / `2.14.4` | 內建 OpenAPI 與 Pydantic 強型別數值邊界驗證（自動回傳 422），輕量高速 |
| **前端介面** | 原生 HTML5 / CSS3 / Vanilla JS / Inline SVG | 無 `package.json` | 零第三方 JS/CSS 套件 | 零建置鏈、單檔 `index.html` 直接由 FastAPI 託管，避免框架膨脹與供應鏈風險 |
| **統計解釋模型** | `statsmodels` | `>=0.14.1` | `0.15.0` | 原生支援 MLE Logit、颱風群聚穩健標準誤（`cov_type="cluster"`）、VIF 與 L1 防分離回退 |
| **機器學習模型** | `scikit-learn` + `xgboost` + `joblib` | `>=1.4.0` / `>=2.0.3` / `>=1.3.2` | `1.9.1` / `3.4.1` / `1.6.0` | Pipeline 封裝缺值中位數補值與模型；XGBoost 捕捉門檻非線性與交互作用 |
| **模型可解釋性** | `shap` | `>=0.45.0` | `0.54.1` | `TreeExplainer` 針對樹模型提供精確多項式時間之全域與單筆特徵貢獻拆解 |
| **資料處理與爬蟲** | `pandas`, `numpy`, `requests`, `beautifulsoup4`, `lxml` | `>=2.2.0` / `>=1.26.0` / `>=2.31.0` / `>=4.12.0` / `>=5.1.0` | `3.1.1` / `2.5.5` / `2.34.2` / `4.15.0` / `6.1.3` | 表格資料向量化處理與高效率政府網頁 HTML 解析 |
| **設定與環境變數** | `pyyaml`, `python-dotenv` | `>=6.0.1`, `>=1.0.1` | `6.0.4`, `1.2.4` | 宣告式管理法定基準／Schema，透過 `.env` 隔離 API 金鑰 |
| **離線視覺化** | `matplotlib` (`Agg` 後端) | `>=3.8.0` | `3.11.2` | 離線產出高解析 SHAP 與曲線 PNG 報表（Web 主介面已改用原生 SVG） |
| **測試工具** | `pytest`, `httpx` | `>=8.0.0`, `>=0.27.0` | `9.2.0`, `0.28.1` | 支援參數化單元測試與 FastAPI `TestClient` 端點整合測試 |
| **資料儲存層** | 本地檔案分層（CSV / JSON / Joblib） | 無外部資料庫套件 | N/A | 樣本量僅 1,474 列（<1 MB），檔案型分層足以滿足版本控管與毫秒載入；**⚠️ RDBMS / Redis 目前尚未實作** |
| **容器化與 CI/CD** | GitHub Actions CI + `requirements-lock.txt` | `.github/workflows/ci.yml`（Python 3.11 / 3.13） | 已鎖定 57 項驗證套件版本 | 每次 Push / PR 自動執行 `pytest -v`；**⚠️ `Dockerfile` 與 `docker-compose.yml` 目前尚未實作** |

---

## 3. 程式碼目錄與模組職責（Codebase & Modules）

### 3.1 專案目錄樹（實際檔案結構）

```text
typhoon-dayoff-predictor/
├── .env.example                           # 環境變數範本（CWA_API_KEY、HTTP 逾時與限速）
├── .gitignore                             # 排除 .env、.venv、data/raw/cwa_weather/codis_yearly/ 等
├── .github/workflows/ci.yml               # GitHub Actions CI（Python 3.11 / 3.13 自動跑 pytest）
├── pyproject.toml                         # 專案元資料與 pytest 設定 (pythonpath=["."], addopts="-v")
├── requirements.txt                       # Python 套件最低版本清單
├── requirements-lock.txt                  # 完整鎖定版本清單（57 項套件，供精確重現環境）
├── README.md                              # 本文件（9 大章節總覽與審查報告）
├── PRODUCT.md                             # 產品願景、核心工作流與互動規範
├── DESIGN.md                              # 台灣氣象海圖編輯式設計系統與色彩字體規範
├── docs/                                  # 4 大子系統深度技術文件
│   ├── 01_etl_data_pipeline.md
│   ├── 02_features_and_ml_modeling.md
│   ├── 03_inference_and_fastapi_backend.md
│   └── 04_interactive_map_frontend.md
├── configs/                               # 宣告式領域規則與資料契約
│   ├── county_thresholds.yaml             # 22 縣市法定雨量／風速門檻（含基隆 2026 修法歷史覆寫）
│   ├── county_neighbors.yaml              # 7 大生活圈與 22 縣市相鄰關係（金門／連江為空清單）
│   ├── pipeline_config.yaml               # 執行範圍 (national_8yr)、選舉日、路徑與 <500m 測站濾波參數
│   └── data_schemas.yaml                  # 5 張核心表 Schema 與值域驗證規則
├── data/
│   ├── templates/                         # 靜態官方資料標準 CSV 範本與填報說明 (README.md + 4 CSV)
│   ├── raw/                               # 本地原始快取層 (cwa_weather/tdb, codis_yearly[5.13GB], dgpa_holidays, calendar, static_manual)
│   ├── interim/                           # 清洗後中繼表 (67 陸警日、42,797 測站日、1,474 縣市氣象與停班課、2,922 日曆)
│   └── processed/                         # merged_dataset.csv, features_dataset.csv 及兩份 JSON 稽核報表
├── outputs/
│   ├── models/                            # xgb_model.joblib, logistic_sklearn.joblib, model_metadata.json, feature_defaults.json
│   ├── reports/                           # training_summary.json, logistic_weights.csv, shap_feature_importance.csv, feature_vif.csv
│   └── figures/                           # 離線繪製 PNG (shap_importance_bar, shap_summary_beeswarm, weather_probability_curves)
├── src/
│   ├── utils/
│   │   ├── config_loader.py               # YAML 載入、.env 安全讀取、日期敏感法定門檻計算
│   │   ├── county_normalizer.py           # 22 縣市正體「臺」正規化與歧義拒絕
│   │   ├── http_client.py                 # 共用 HTTP Retry + 指數退避 Session 工廠 (429/5xx)
│   │   └── schema_validator.py            # DataFrame / CSV Schema 契約檢核與 CLI
│   ├── etl/
│   │   ├── fetch_typhoon_list.py          # CWA TDB 歷年陸警颱風清單抓取與日期展開
│   │   ├── fetch_cwa_weather.py           # CODiS 多執行緒年度抓取、Sentinel 清洗、<500m 聚合 + OpenData 客戶端
│   │   ├── fetch_dgpa_holidays.py         # 人事行政總處歷史公告爬取、斷句除明日與全縣停班課解析
│   │   ├── fetch_calendar.py              # 台灣政府辦公日曆表抓取
│   │   ├── build_mayors_politics.py       # CEC 73 筆首長名錄 + 監察院政治獻金串流聚合
│   │   └── merge_dataset.py               # 多源主鍵合併、任期區間 Join、Lag-1 災損對齊與稽核報表
│   ├── features/
│   │   └── build_features.py              # 法定風雨比率、政治／選舉／地理分區特徵與推論預設值匯出
│   └── models/
│       ├── evaluate.py                    # VIF、分類指標、5 區間校準、Logit 摘要表、曲線資料與離線繪圖
│       ├── train.py                       # 4 套 Statsmodels Logit、Sklearn Logistic、XGBoost + TreeSHAP 雙軌 CV 訓練
│       └── predict.py                     # TyphoonDayOffPredictor 推論核心、歷史重播引擎與 CLI
├── app/
│   ├── main.py                            # FastAPI 應用程式工廠、Pydantic 請求模型與 7 支 REST API
│   └── static/
│       ├── index.html                     # 2,584 行純原生互動海圖與分析驗證工作台
│       └── taiwan_map.json                # 26.3 KB 預編譯 22 縣市向量路徑與 3 離島框座標
└── tests/                                 # 8 支 pytest 自動化測試檔（實測 82 項全數通過）
    ├── test_configs.py
    ├── test_dgpa_parser.py
    ├── test_feature_engineering.py
    ├── test_merge_dataset.py
    ├── test_predict_and_api.py
    ├── test_schema_validator.py
    ├── test_training_pipeline.py
    └── test_weather_aggregation.py
```

### 3.2 關鍵程式碼檔案與模組職責對照表

| 檔案路徑 | 所屬子系統 | 負責之具體功能 | 主要相依模組 |
| --- | --- | --- | --- |
| `configs/county_thresholds.yaml` | 系統 1 | 22 縣市法定雨量（平地／山區均值）、風速門檻與基隆修法歷史覆寫 | 被 `config_loader.py` 讀取 |
| `configs/county_neighbors.yaml` | 系統 1 | 7 大生活圈與 22 縣市鄰接表（供 `neighbor_holiday_flag`） | 被 `config_loader.py`, `merge_dataset.py` 讀取 |
| `configs/pipeline_config.yaml` | 系統 1 | 管線範圍（預設 `national_8yr`）、選舉日期表、路徑與測站 `<500m` 濾波規則 | 被所有 ETL、訓練、推論與 FastAPI 模組讀取 |
| `configs/data_schemas.yaml` | 系統 1 | 5 張資料表之主鍵、型別、值域與正則契約定義 | 被 `schema_validator.py` 讀取 |
| `src/utils/county_normalizer.py` | 系統 1 | 統一 22 縣市「臺」字正體並拒絕歧義簡稱（如 `"新竹"`、`"嘉義"`） | 無內部相依（最底層基礎模組） |
| `src/utils/config_loader.py` | 系統 1 | 讀取 `.env`（攔截佔位 `CWA_API_KEY`）、載入 YAML、計算指定日期之法定雨量基準 | `county_normalizer.py`, `pyyaml`, `python-dotenv` |
| `src/utils/schema_validator.py` | 系統 1 | 依 `data_schemas.yaml` 執行型別、主鍵唯一性、區間與日期順序檢查並回傳結構化報告 | `config_loader.py`, `county_normalizer.py` |
| `src/utils/http_client.py` | 系統 1 | 提供共用 `build_retry_session()`（3 次指數退避重試 `429/500/502/503/504`）供全部 ETL 爬蟲共用 | `requests`, `urllib3` |
| `src/etl/fetch_typhoon_list.py` | 系統 1 | 抓取 CWA TDB 歷年警報清單與詳情頁，濾除純海警並展開 67 個陸警日 | `config_loader.py`, `schema_validator.py`, `bs4` |
| `src/etl/fetch_cwa_weather.py` | 系統 1 | 多執行緒年度抓取 CODiS（具指數退避重試）、清洗異常碼、強制排除 `C1` 風速與 `>=500m` 高山站風速聚合；內含 `CWAOpenDataClient` | `config_loader.py`, `county_normalizer.py`, `requests` |
| `src/etl/fetch_dgpa_holidays.py` | 系統 1 | 爬取 DGPA 歷史停班課列表與日快照，民國轉西元、斷句移除「明日」公告與區分局部／全縣停班課 | `config_loader.py`, `county_normalizer.py`, `schema_validator.py` |
| `src/etl/fetch_calendar.py` | 系統 1 | 抓取 2018–2025 共 2,922 日台灣政府辦公日曆表（含補班日與國定假日） | `config_loader.py`, `requests` |
| `src/etl/build_mayors_politics.py` | 系統 1 | 結合 73 筆已驗證 CEC 首長任期與串流解析之監察院 `incomes.csv`，計算企業政治獻金比率 | `config_loader.py`, `county_normalizer.py`, `schema_validator.py` |
| `src/etl/merge_dataset.py` | 系統 1 | 展開 22×67 主鍵骨幹，執行首長任期區間 Join、Lag-1 災損防洩漏對齊、前一年社經 Join 與稽核報表輸出 | `config_loader.py`, `county_normalizer.py`, `schema_validator.py` |
| `src/features/build_features.py` | 系統 2 | 計算相對法定風雨比率（與推論共用）、任期比率、選舉期、4 地理分區虛擬變數、篩除不可用特徵並匯出 `feature_defaults.json` | `config_loader.py`, `county_normalizer.py` |
| `src/models/evaluate.py` | 系統 2 | 計算 VIF、分類指標（ROC-AUC/PR-AUC/F1/Brier）、5 區間機率校準表、Logit 報表、41 點氣象曲線資料與離線 matplotlib 圖 | `build_features.py`, `scikit-learn`, `statsmodels`, `matplotlib` |
| `src/models/train.py` | 系統 2 | 執行 4 套群聚標準誤 Statsmodels Logit、雙軌 5-Fold CV（`StratifiedKFold` + `TyphoonGroupKFold`）、校準 XGBoost 與全域 TreeSHAP 並序列化產物 | `build_features.py`, `evaluate.py`, `config_loader.py`, `xgboost`, `shap`, `joblib` |
| `src/models/predict.py` | 系統 3 | 實作 `TyphoonDayOffPredictor`（預初始化 TreeExplainer、四層來源追蹤補值、風險分級、歷史重播）與 CLI 推論介面 | `build_features.py`, `config_loader.py`, `county_normalizer.py`, `shap`, `joblib` |
| `app/main.py` | 系統 3 | 建立 FastAPI 應用工廠、定義 `PredictionRequest` Pydantic 驗證與 7 支 `/api/*` 端點、掛載 `/static` 與 `/figures` | `predict.py`, `config_loader.py`, `fastapi`, `pydantic` |
| `app/static/index.html` | 系統 4 | 單頁互動海圖工作台（即時預報試算、23 場歷史颱風重播、原生 SVG 校準與機率曲線、4 情境統計表） | 呼叫 `app/main.py` API 與 `app/static/taiwan_map.json` |
| `app/static/taiwan_map.json` | 系統 4 | 預編譯 22 縣市 SVG `path`（含臺北市／嘉義市 `evenodd` 內孔）與 3 離島框座標 | 由 `index.html` 靜態讀取 |

---

## 4. 資料來源與處理管線（Data Pipeline）

> 完整原始碼級細節請參閱 [`docs/01_etl_data_pipeline.md`](docs/01_etl_data_pipeline.md)。

### 4.1 資料來源盤點

| 來源類型 | 資料名稱與來源 | 認證方式 | 取得頻率 | 實測資料量與狀態 |
| --- | --- | --- | --- | --- |
| 政府公開網站 API/HTML 爬蟲 | 中央氣象署颱風資料庫 TDB（`rdc28.cwa.gov.tw`） | 免金鑰（需 `Referer`） | 手動執行 CLI 離線更新 | 23 場陸警颱風、67 個陸警日（2018–2025） |
| 政府公開 JSON API 爬蟲 | 中央氣象署 CODiS（`codis.cwa.gov.tw`） | 免金鑰（需 `Referer`） | 手動執行 CLI 離線更新 | 42,797 筆測站日觀測 → 1,474 筆縣市日聚合（快取 5,012 檔 / 5.13 GB） |
| 政府 OpenData API | 中央氣象署氣象資料開放平臺（`opendata.cwa.gov.tw`） | `.env` `CWA_API_KEY` | ⚠️ **客戶端已實作，尚未接入排程或即時 Web 推論** | 支援 `O-A0001/2/3-001` 與 `W-C0034-001` |
| 政府公開網頁爬蟲 | 行政院人事行政總處停班課歷史專區（`dgpa.gov.tw` `uid=374`） | 免金鑰 | 手動執行 CLI 離線更新 | 1,474 筆縣市日公告（放假 338 筆 = 22.93%，0 筆需人工覆核） |
| 第三方開放資料鏡像 | 台灣辦公日曆表（`cdn.jsdelivr.net/gh/ruyut/TaiwanCalendar`） | 免金鑰 | 手動執行 CLI 按年抓取 | 2,922 日（2018–2025） |
| 第三方開放資料鏡像 + 程式碼名錄 | 監察院政治獻金（`lydata.ronny-s3.click/incomes.csv`）＋ CEC 名錄 | 免金鑰 | 手動執行 CLI 串流聚合 | 73 筆首長任期；104 筆無獻金資料（2014 屆與代理首長）保持合法 `NaN` |
| 本地靜態官方 CSV（選用） | 歷史災損 `disaster_history.csv`、縣市社經 `county_socioecon.csv` | 無 | 手動置入並通過 Schema 驗證 | ⚠️ **目前尚未匯入真實檔（7 項衍生特徵維持 100% 缺值並自動排除訓練）** |
| 使用者即時輸入 | 瀏覽器表單／滑桿或 CLI 旗標 | 無 | 即時互動（每次 `POST /api/predict`） | 4 個必填預報欄位＋選填首長／日期覆寫 |

### 4.2 資料清洗、轉換與儲存流程（無文字 Chunking / Embedding）

> **架構確認**：本專案處理結構化氣象數值與類別表單資料，採用確定性規則清洗與法定基準縮放，**不使用文本切塊（Chunking）或向量嵌入（Embedding）**。

```mermaid
flowchart LR
    A["原始快取 (data/raw/)\nCODiS JSON / DGPA HTML\nTDB / 日曆 / 獻金"] --> B["清洗與異常濾波\n1. CODiS T/-9.8 -> 0.0mm\n2. 負值故障碼 -> NaN\n3. C1 雨量站禁計風速\n4. 排除 >=500m 高山站風速"]
    B --> C["公告語意狀態機\n1. 民國轉西元 ISO\n2. 斷句剔除明天/明日\n3. 排除部分區域與僅停課"]
    C --> D["防洩漏多源合併\n1. 主鍵 (date,county,typhoon)\n2. 首長任期區間 Join\n3. Lag-1 前次災損對齊\n4. 前一年社經對齊"]
    D --> E["特徵工程與模型縮放\n1. 轉換為相對法定比率 ×100\n2. 剔除 days_to_election\n   與 max_rain_ratio\n3. 納入 4 地理分區虛擬變數"]
    E --> F["分層檔案儲存\nmerged_dataset.csv\nfeatures_dataset.csv\nxgb_model.joblib + JSON 報表"]
```

---

## 5. 前後端分工與 API 呼叫機制（Frontend / Backend & APIs）

> 完整細節請參閱 [`docs/03_inference_and_fastapi_backend.md`](docs/03_inference_and_fastapi_backend.md) 與 [`docs/04_interactive_map_frontend.md`](docs/04_interactive_map_frontend.md)。

### 5.1 前後端邊界與職責切分

| 責任維度 | 前端（`app/static/index.html`） | 後端（`app/main.py` + `src/models/predict.py`） |
| --- | --- | --- |
| **狀態管理** | 維護全域 `state` 物件（當前分頁、模式 `forecast`/`replay`、地圖圖層 `actual`/`prob`、選中縣市、防抖計時器與最新推論結果） | 無 Session 狀態；僅維護延遲初始化的唯讀模型單例 `state["predictor"]` 與歷史重播 DataFrame 快取 |
| **輸入驗證** | 檢查雨量／風速／陣風非負數並於 `#errBox` 顯示紅字提示；滑桿與數值輸入即時雙向夾限 | Pydantic `PredictionRequest` 強制檢查數值型別與合理物理區間（失敗回 `422`）；業務層驗證 22 縣市名與 ISO 日期（失敗回 `400`） |
| **商業邏輯** | 僅做顯示用途之蒲福風級近似換算、CWA 雨量等級文字與法定比率預覽條 | 權威法定門檻查找（含日期覆寫）、四層預設補值與來源追蹤、XGBoost／Logistic 機率推論、TreeSHAP 計算與歷史颱風批次推估 |
| **資料視覺化與渲染** | 原生 DOM 與 Inline SVG 繪製 22 縣市互動海圖、機率校準圖、氣象機率曲線、SHAP 條圖與 4 情境羅吉斯統計表 | 僅回傳純淨結構化 JSON（另掛載離線 matplotlib PNG 於 `/figures` 備查） |

### 5.2 API Endpoints 與路由總表（`app/main.py`）

| Method | Path | 用途 | Request 規格重點 | Response 規格重點 | 錯誤碼 |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/` | 託管前端單頁應用 `index.html` | 無；回應附 `Cache-Control: no-store` | `text/html` (`FileResponse`) | `404` |
| `MOUNT` | `/static/*` | 靜態資源（含 `taiwan_map.json`） | 檔案路徑 | 靜態 JSON / 資源 | `404` |
| `MOUNT` | `/figures/*` | 離線 matplotlib 統計圖表 | 檔案路徑 | `image/png` | `404` |
| `GET` | `/api/health` | 服務與模型健康檢查 | 無 | `{status, n_samples, active_features}` | `500` |
| `GET` | `/api/counties` | 取得 22 縣市法定門檻與現任首長預設 | 無 | `{counties: [...]}`（22 筆完整 profile） | — |
| `GET` | `/api/county-defaults/{county}` | 查詢單一縣市法定基準與預設 | Path: `county`（自動正規化） | 單筆縣市 profile（門檻、現任首長、政黨、獻金等） | `400` |
| `POST` | `/api/predict` | 即時推估放假機率與單筆 SHAP 拆解 | JSON: 必填 `county`, `forecast_avg_rain_mm` (`0–3000`), `forecast_avg_wind_ms` (`0–100`), `forecast_max_gust_ms` (`0–120`) ＋ 選填 10 欄 | `{xgb_probability_pct, logistic_probability_pct, recommendation, risk_level, statutory_summary, top_3_factors, all_factors, disclaimer}` | `400`, `422` |
| `GET` | `/api/model-insights` | 取得驗證報告、全域 SHAP、4 套 Logit、VIF 與 SVG 曲線數據 | 無 | `{training_scope, metrics, shap_global_weights, logistic_weights_by_model, vif_table, weather_curves_data, calibration_bins, figures}` | — |
| `GET` | `/api/typhoons` | 取得 23 場歷史陸警颱風摘要清單 | 無 | `{typhoons: [{typhoon_id, typhoon_name, intensity, dates, peak_date, peak_holidays, ...}]}` | — |
| `GET` | `/api/typhoons/{typhoon_id}` | 取得單場颱風指定日期 22 縣市實測與預測重播 | Path: `typhoon_id`；Query: `obs_date`（選填，預設 `peak_date`） | `{typhoon_id, typhoon_name, date, available_dates, n_actual_holidays, counties: [...]}` | `404` |

### 5.3 前端非同步呼叫與錯誤處理實作
- **並行初始化**：`init()` 透過 `Promise.all` + 共用 `fetchJson()` 一次並行發送 4 支 `GET` 請求（`/api/counties`、`/api/model-insights`、`/static/taiwan_map.json`、`/api/typhoons`），均先驗證 `resp.ok` 後再解析 JSON，避免非 JSON 錯誤頁導致語法錯誤。
- **防抖即時試算與競態保護**：`schedulePredict(immediate)` 對滑桿拖動施加 `120ms` Debounce，對地圖點選與基準案例切換施加 `10ms` 近即時觸發；`runLivePredict()` 與 `loadTyphoonReplay()` 各自維護獨立 `AbortController`，快速連續操作時主動取消前一個尚未完成的 `fetch` 並忽略 `AbortError`，真實例外則透過 `#errBox` 清楚提示。

---

## 6. Gemini API 與 Token 使用及花費分析（LLM & Cost）

### 6.1 全程式碼庫實證盤點結果
經對 `src/`、`app/`、`configs/` 與 `requirements.txt` 進行關鍵字與依賴全面掃描（包含 `gemini`、`google-genai`、`google.generativeai`、`openai`、`anthropic`、`langchain`、`litellm`）：
- **掃描結果**：**0 筆命中**。本專案**完全沒有呼叫 Gemini API 或任何其他外部 LLM API**。
- **系統執行期 Token 消耗量**：**`0` Input Tokens / `0` Output Tokens**。
- **系統執行期 LLM API 花費**：**單次請求 `USD 0`；每日 1,000 次請求 `USD 0`；每月 30,000 次請求 `USD 0`**。

### 6.2 為何不使用 LLM 而採用確定性 ML + TreeSHAP？
1. **零幻覺與數值可稽核**：颱風假決策涉及法定風雨門檻比較（`13.9 m/s`、`24.5 m/s`、各縣市雨量基準）與歷史樣本統計檢定；`XGBoost + TreeSHAP` 與 `Statsmodels Clustered-SE Logit` 具 100% 數學可重現性，不會產生 LLM 機率幻覺。
2. **毫秒級互動與零邊際費用**：使用者拖動蒲福風級滑桿每 120ms 觸發一次推論，預初始化之本地 `TreeExplainer` 可於毫秒內完成運算且無 Token 計費或外部 Rate Limit 問題。

### 6.3 未來選用擴充估算參考（⚠️ 目前尚未實作）
若未來規劃新增「一鍵生成新聞稿／氣象決策白話簡報」功能並串接 `gemini-2.5-flash`（以下為估算假設，程式碼中尚未實作）：
- **估算假設**：每次請求將 `/api/predict` 之精簡 JSON（約 450 Input Tokens，含 System Prompt）送入 LLM，限制輸出 250 字內繁體中文決策摘要（約 350 Output Tokens），不啟用 Streaming 或 Context Caching。
- **推算消耗量**：單次約 800 Tokens；每日 1,000 次請求約 **450K Input Tokens + 350K Output Tokens / 日**（每月約 13.5M Input + 10.5M Output Tokens）。以 Gemini Flash 級別公開定價量級（Input 約 `USD 0.15–0.30 / 1M tokens`、Output 約 `USD 0.60–2.50 / 1M tokens`，實際費率以導入當下 Google AI 官方定價頁為準）估算，每日 1,000 次約為 **每月數美元至數十美元等級**，建議搭配相同輸入雜湊快取降低重複呼叫。

---

## 7. 效能優化技術盤點（Performance Optimization）

### 7.1 程式碼中已實際採用之效能優化

| 優化手段 | 實際檔案位置 | 具體實作機制 | 實測／預期效益 |
| --- | --- | --- | --- |
| **CODiS 年度整批拉取＋多執行緒併發** | `src/etl/fetch_cwa_weather.py` | 以 `type=report_month` 單次請求取得整個測站全年逐日觀測，搭配 `ThreadPoolExecutor(max_workers=6)` 併行拉取 | 請求數由「測站 × 陸警日」大幅縮減為「測站 × 年份」，加速數十倍 |
| **多層本地磁碟快取** | `src/etl/fetch_*.py`, `build_mayors_politics.py` | 所有外部政府資料均寫入 `data/raw/`（CODiS 快取 5,012 檔 / 5.13 GB）並預設 `use_cache=True` | 離線重跑全台灣 8 年資料合併與重訓僅需數秒，零重複網路等待 |
| **大檔串流逐列聚合** | `src/etl/build_mayors_politics.py` | 使用 `requests.get(..., stream=True)` + `csv.DictReader(resp.iter_lines())` 串流處理監察院 `incomes.csv` | 避免將龐大全國所有候選人政治獻金明細整檔載入 RAM |
| **啟動預熱、執行緒安全單例與 TreeExplainer 預初始化** | `app/main.py`, `src/models/predict.py` | FastAPI `lifespan` 啟動時預熱 `xgb_pipe`、`logit_pipe`、`shap.TreeExplainer` 與 `_history_df`（搭配 `threading.Lock` 雙重檢查保護） | 消除冷啟動延遲與首次併發重複載入，單次推論＋SHAP 達毫秒級 |
| **HTTP GZip 回應壓縮** | `app/main.py` | 掛載 `GZipMiddleware(minimum_size=1000)` 自動壓縮大型 JSON 與靜態地圖 | 大幅縮減 `taiwan_map.json`（26.3 KB）與 `/api/model-insights` 網路傳輸體積 |
| **歷史颱風重播向量化批次推論** | `src/models/predict.py` (`get_typhoon_replay`) | 一次對該日 22 縣市特徵矩陣執行單次 `predict_proba(X_day)` | 避免 22 次逐縣市迴圈呼叫模型推論 |
| **離線向量地圖簡化預編譯** | `app/static/taiwan_map.json` | 離線由 `taiwan-atlas/counties-10t.json` 簡化為僅 **26.3 KB** 之純路徑 JSON 由 `/static` 提供 | 頁面載入無須執行期 TopoJSON 解碼與外部 CDN 地圖下載 |
| **前端並行初始化＋120ms 防抖＋AbortController** | `app/static/index.html` | `init()` 使用 `Promise.all` 並行載入 4 支端點；滑桿採 `120ms` Debounce 並以 `AbortController` 取消過期請求 | 縮短首屏可互動時間（TTI），防止滑桿風暴請求與回應亂序 |
| **原生 SVG 取代靜態大圖** | `app/static/index.html` (`renderCalibrationSvg`, `renderCurvesSvg`) | 直接依 JSON 數值繪製校準與機率曲線 SVG，不載入 3 張共 ~390 KB 之 matplotlib PNG | 減少網路傳輸量且在 HiDPI 螢幕維持無損銳利度 |

### 7.2 尚未實作之效能機制（誠實標註）
- `⚠️ 目前尚未實作`：**Redis / API 回應結果快取**（相同參數呼叫 `/api/predict` 每次皆重新計算 TreeSHAP）。
- `⚠️ 目前尚未實作`：**非同步 `async def` 路由與非同步 HTTP 爬蟲（`aiohttp`/`httpx.AsyncClient`）**（目前 FastAPI 端點皆為同步 `def`，由 ThreadPool 執行）。
- `⚠️ 目前尚未實作`：**資料庫索引與查詢優化**（因全系統採檔案式儲存，無 SQL 資料庫）。

---

## 8. 測試與驗證報告（Testing & QA）

### 8.1 自動化測試實測結果（2026-12-14 實執行）

實測執行指令：
```powershell
.venv\Scripts\python.exe -m pytest -v
```

- **測試環境**：Windows (`win32`)、Python `3.13.7`、`pytest 9.2.0`、`anyio 4.16.0`
- **實測結果**：**`84 passed, 0 failed, 55 warnings in 12.70s`**（通過率 **100%**）
- **覆蓋率數據**：`⚠️ 目前尚未實作`（`.venv` 未安裝 `pytest-cov`，故無法提供行／分支覆蓋率百分比，嚴禁估算編造）。

#### 8 支測試檔案通過細項與驗證範疇

| 測試檔案 | 測試案例數 | 實測結果 | 驗證內容重點 |
| --- | ---: | :---: | --- |
| `tests/test_configs.py` | 21 | ✅ 全過 | 22 縣市常數數量、縣市正規化與歧義拒絕、法定雨量均值與基隆 2026 歷史覆寫、鄰縣完整性、`.env` 佔位金鑰攔截、**共用 HTTP Retry Adapter 驗證** |
| `tests/test_dgpa_parser.py` | 24 | ✅ 全過 | 民國轉西元日期、全縣／下午／晚上停班課、**剔除「明天／明日」隔日公告**、區分鄉鎮區／學校局部停班課、HTML 表格解析 |
| `tests/test_weather_aggregation.py` | 21 | ✅ 全過 | CODiS 微量 `T`／`-9.8` 轉 `0.0`、負值故障碼轉 `NaN`、測站代碼分類、`C1` 雨量站防風速稀釋、**排除 `>=500m` 高山站風速同時保留山區降雨** |
| `tests/test_schema_validator.py` | 7 | ✅ 全過 | 4 份 `data/templates/*.csv` 標頭與 Schema 一致性、首長與災損合法／非法 Mock 列檢核、CLI 退出碼 |
| `tests/test_merge_dataset.py` | 4 | ✅ 全過 | 陸警日期展開、**Lag-1 前次災損防洩漏對齊**、12/25 就職交界任期 Join、前一年社經與鄰縣連動端對端合併 |
| `tests/test_feature_engineering.py` | 3 | ✅ 全過 | 陳智昆（2024）法定風雨比率與修法覆寫、選舉期／任期比率計算、全缺值／零變異特徵自動排除 |
| `tests/test_predict_and_api.py` | 3 | ✅ 全過 | `TyphoonDayOffPredictor` 必填自動補值與選填來源追蹤、FastAPI 全路由（含 422/404、**HTTP 安全標頭與 GZip 壓縮驗證**）、**正式模型品質門檻迴歸檢查**（跨颱風 AUC ≥ 0.85、Brier ≤ 0.13、VIF < 5） |
| `tests/test_training_pipeline.py` | 1 | ✅ 全過 | 120 筆合成資料端對端訓練（雙軌 CV、Logit 權重表、VIF、SHAP 圖表、Joblib 重新載入推論） |
| **總計** | **84** | **84/84 PASSED** | **耗時 12.70s，0 失敗** |

#### 55 則測試警告（Warnings）實證歸因
1. **1 則 `StarletteDeprecationWarning`**：FastAPI `TestClient` 內部使用 `httpx`，新版 Starlette 提示未來建議改用 `httpx2`。
2. **54 則 `statsmodels` VIF 數值條件數／秩虧警告**（`UserWarning: poorly conditioned` 與 `SingularMatrixWarning`）：僅發生於 `test_predict_and_api.py` 與 `test_training_pipeline.py` 的小型合成 Mock 資料矩陣（該測試腳本故意僅構造 4 縣市導致部分固定特徵線性相依）；**正式 1,474 筆真實資料訓練產出之 `outputs/reports/feature_vif.csv` 全數 VIF 介於 `1.033–3.035`，0 項共線警告**。

### 8.2 前端設計品質審查實證
- 靜態與即時頁面（`http://127.0.0.1:8088/`）經 `impeccable detect` 驗證：**0 項反模式、0 項警告**。

### 8.3 目前缺乏自動化測試的關鍵風險模組
- `⚠️ 目前尚未實作`：**外部爬蟲錄製 HTTP 契約測試**（`fetch_typhoon_list.py`、`fetch_cwa_weather.py`、`fetch_dgpa_holidays.py`、`fetch_calendar.py`、`build_mayors_politics.py` 雖已接入共用 Retry Adapter 並通過單元測試，但尚未有錄製真實外部 HTTP Payload 之契約測試）。
- `⚠️ 目前尚未實作`：**前端瀏覽器自動化 E2E 測試**（如 Playwright 測試地圖點選、滑桿連動、歷史重播圖層切換與行動版排版）。
- `⚠️ 目前尚未實作`：**高併發壓力測試與安全性滲透測試**。

---

## 9. 批判性審查：結果是否會有被 Judge（質疑／扣分）的空間？（Critical Review）

切換為**嚴格的技術審查官與挑剔的資料科學評審**視角，以下從四大維度誠實揭露所有可能被挑戰或扣分的弱點，並逐項附上**具體且低成本的優先補強建議**：

### 9.1 數據與結果準確性

| # | 可能被 Judge 的弱點（實證依據） | 嚴重度 | 具體且低成本的優先補強建議 |
| --- | --- | :---: | --- |
| **D1** | **事前預報 vs. 事後實測偏移（Train-Serve Skew）**：模型以 CODiS「事後整日實測觀測值」訓練（歷史放假日平均雨量中位數僅約 `45.9 mm`，因颱風轉向減速時實測常低於前一晚預報），但線上 `/api/predict` 接收「前一晚 20:00 預報值」。若使用者輸入高度保守的高估預報值，模型推估機率可能偏樂觀。 | 高 | 短期：持續於結果區與 API `disclaimer` 明確揭示「事後實測訓練 vs. 事前預報輸入」邊界（已於 `predict.py` 第 333 行落實）。中期：保留 CWA 歷史 24h 預報歸檔（`W-C0034-001` 警特報文字）作為未來重訓特徵，消除訓練推論口徑差。 |
| **D2** | **7 項原設計特徵全為缺值＋104 筆政治獻金缺值**：`merge_audit_report.json` 顯示 `prev_casualties`、`prev_agri_loss` 與 5 項 `county_socioecon` 指標目前為 100% `NaN`（自動排除訓練），另 `corp_donation_ratio` 有 104 筆（7.06%）、`birth_date` 有 13 筆（0.88%）以中位數補值。評審可能質疑「未完整驗證原專案規格之災害記憶與社經假說」。 | 中高 | 從行政院主計總處縣市統計網一次匯出 2017–2024 年 22 縣市 5 項指標填入 `data/raw/static_manual/county_socioecon.csv`（約 176 列，耗時 < 1 小時），再重跑 `merge_dataset` → `build_features` → `train` 即可立即解鎖 5 項控制變項。 |
| **D3** | **全 22 縣市同步展開膨脹簡單負樣本**：`merge_dataset.py` 將每個陸警日對全台 22 縣市做笛卡爾展開，即使颱風僅掠過恆春半島（如天兔），未列入警戒區的基隆／馬祖亦列入負樣本，可能虛增整體 Accuracy（84.7%）與 ROC-AUC。 | 中 | 在 `evaluate.py` 新增「僅限有列入陸上警戒區縣市」或「排除無風無雨（三項比皆 <20%）之邊緣子集」分層評估指標（`model6_below_legal_std` 已部分揭露，建議一併輸出於 `training_summary.json` 並附於報告頁）。 |
| **D4** | **首長名錄硬編碼於 Python 且高度依賴非官方第三方鏡像**：`MAYOR_TERMS_2018_2026` 硬寫於 `src/etl/build_mayors_politics.py`（2026-12-25 換屆後即過時）；日曆與政治獻金分別依賴 `cdn.jsdelivr.net/gh/ruyut/TaiwanCalendar` 與 `lydata.ronny-s3.click/incomes.csv`，若第三方站點下線將導致重跑失敗。 | 中 | 將 2014–2026 首長名錄抽離為獨立版控 CSV，並於 `fetch_calendar.py` / `build_mayors_politics.py` 加入 `data.gov.tw` 官方備援與本地快取優先保護。 |
| **D5** | **`CWAOpenDataClient` 尚未串接至前端即時預報**：`fetch_cwa_weather.py` 第 533–564 行雖實作了安全讀取 `.env` 的 OpenData 客戶端，但目前無任何路由呼叫，使用者仍須手動看氣象署新聞後自行拉滑桿。 | 低中 | 新增 `GET /api/live-warning` 選用端點（當 `.env` 有設定 `CWA_API_KEY` 時抓取最新 `W-C0034-001` 並快取 10 分鐘，未設金鑰則回傳 `{available: false}` 維持優雅降級）。 |

### 9.2 穩定性與邊界條件

| # | 可能被 Judge 的弱點（實證依據） | 嚴重度 | 狀態／優先補強建議 |
| --- | --- | :---: | --- |
| **S1** | **前端非同步競態條件與初始化錯誤處理**：`runLivePredict()` 與 `loadTyphoonReplay()` 已補上獨立 `AbortController`，且 `init()` 已全面改採檢查 `resp.ok` 之 `fetchJson()`。 | 已修補 ✅ | 已完成於 `app/static/index.html` |
| **S2** | **ETL 爬蟲 HTTP 重試機制**：已建立共用 `src/utils/http_client.py`（`build_retry_session` 3 次退避重試 `429/5xx`）並導入全部爬蟲與 `CWAOpenDataClient`。 | 已修補 ✅ | 已完成於 `src/utils/http_client.py` 及 5 支 ETL 腳本 |
| **S3** | **公網暴露缺乏速率限制（Rate Limiting）**：雖已於 `app/main.py` 加上 `lifespan` 預熱與 `threading.Lock` 解決冷啟動競態，但 `/api/predict` 每次請求於 CPU 執行 TreeSHAP，若直接對公網開放尚無 `slowapi` 或反向代理限流保護。 | 中 | 若部署至公網，建議於 Nginx / Cloudflare 或 `slowapi` 加上 IP 速率限制（如 `60 req/min`）。 |
| **S4** | **外部 Google Fonts CDN 相依**：`index.html` 載入 Google Fonts；在嚴格內網或離線審查環境可能觸發網路等待或退回系統字體。 | 低 | 維持現有 `display=swap` 與完備中文系統字體後備清單即可；若需完全離線審查環境，改由 `/static/fonts/` 自託管。 |

### 9.3 安全性與合規

| # | 可能被 Judge 的弱點（實證依據） | 嚴重度 | 狀態／優先補強建議 |
| --- | --- | :---: | --- |
| **SEC1** | **前端 DOM XSS 防禦縱深**：`app/static/index.html` 已導入 `escapeHtml()` 並對所有寫入 `innerHTML` 之動態資料欄位完成實體轉義。 | 已修補 ✅ | 已完成於 `app/static/index.html` |
| **SEC2** | **API 無身份驗證與 CORS 策略**：`app/main.py` 已注入 `X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY` 與 `Referrer-Policy` 安全標頭，但仍無 Auth、CSP 與 `CORSMiddleware`。 | 低中（公開展示型工具） | 若未來轉為付費或跨網域前後端分離服務，依環境變數加入 `CORSMiddleware` 白名單、CSP 與 API Key 驗證。 |
| **SEC3** | **正面安全實證**：`.env` 已列於 `.gitignore`、`config_loader.py` 拒絕佔位金鑰、所有數值輸入皆由 Pydantic 嚴格驗界、且**零 LLM 呼叫因此無 Prompt Injection 與外流風險**。 | 良好 ✅ | 維持現有金鑰隔離與輸入邊界驗證規範。 |

### 9.4 可重現性與解釋力

| # | 可能被 Judge 的弱點（實證依據） | 嚴重度 | 狀態／優先補強建議 |
| --- | --- | :---: | --- |
| **R1** | **尚未容器化（無 `Dockerfile`）**：雖已補齊精確版本鎖定檔 `requirements-lock.txt`（57 項套件）與 GitHub Actions CI（`.github/workflows/ci.yml` 自動驗證 Python 3.11/3.13），但尚未提供 `Dockerfile` 一鍵映像部署。 | 低中 | 視雲端部署需求（如 Cloud Run / Render）補上多階段 `python:3.11-slim` Dockerfile（約 15 行）。 |
| **R2** | **`train.py` 註解與未用參數清理**：已同步清理 `src/models/train.py` 頂部 docstring 並移除未使用的 `scale_pos_weight` 參數，確保原始碼與無權重校準機率設計 100% 一致。 | 已修補 ✅ | 已完成於 `src/models/train.py` |
| **R3** | **固定超參數缺乏 Nested CV 調校紀錄**：`XGBClassifier` 超參數（`depth=3`, `lr=0.05`, `reg_lambda=4.0`, `min_child_weight=8`）為人工經驗設定，無系統化 Grid/Optuna 搜尋紀錄。 | 低 | 由於樣本僅 1,474 筆、特徵 14 維，淺樹強正則已是合理選擇；可於文件補充消融比較表，證明 `depth=3` 較深樹具更低跨颱風 Brier Score。 |
| **R4** | **正面解釋力實證**：雙軌 CV（含 `TyphoonGroupKFold` 防洩漏）、颱風群聚穩健標準誤、全部 14 維特徵 `VIF ≤ 3.035`、5 區間機率校準曲線誤差皆 ≤ 4.7%、線上提供 14 維單筆 SHAP 與四層參數來源追蹤表，且已納入自動化品質門檻迴歸測試。 | 優異 ✅ | 屬於本專案面對評審時最具說服力的核心亮點，保持所有數值直接取自 `training_summary.json`。 |

---

## 附錄：快速重現與啟動指令（Quick Start）

```powershell
# 1. 建立環境並安裝套件
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 執行全套自動化測試（實測 84 passed）
pytest -v

# 3. 啟動本機 FastAPI 互動海圖網站（http://127.0.0.1:8088）
uvicorn app.main:app --host 127.0.0.1 --port 8088

# 4. 獨立 CLI 推論測試（2025 丹娜絲颱風 · 臺南市範例）
python -m src.models.predict --county 臺南市 --avg-rain 145 --avg-wind 11.4 --max-gust 26.8

# 5. （選用）重新執行特徵工程與雙模型訓練（使用既有 data/processed/merged_dataset.csv）
python -m src.features.build_features
python -m src.models.train
```
