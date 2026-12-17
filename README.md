# 台灣各縣市颱風假決策分析與預測系統（Typhoon Day-Off Predictor）

整合台灣 2018–2025 年全台 22 縣市、23 場陸上颱風警報、67 個陸警日（共 **1,474 筆真實縣市日觀測**）的氣象觀測、行政院人事行政總處停班課公告、縣市首長背景與官方辦公日曆，建構兼具 **統計歸因分析**、**校準機率預測** 與 **互動海圖重播** 的開源資料科學系統。

---

## 核心功能

- **全台 22 縣市互動海圖試算**：點擊台灣向量地圖切換縣市與法定雨量門檻，透過台灣蒲福風級滑桿（3–15 級）與雨量分級即時試算校準放假機率，同步輸出 **TreeSHAP 前三大影響因子** 與 **全 14 維參數來源追蹤表**。
- **23 場歷史陸警颱風全台重播**：支援逐日回放 2018–2025 年所有陸上颱風警報（如 2025 丹娜絲、楊柳、鳳凰、2024 凱米、山陀兒、康芮等），在地圖上自由切換「人事行政總處實際公告」與「模型校準機率」圖層，並可一鍵將單縣市實測風雨帶入模擬器進行情境假設（What-if）分析。
- **決策因子權重與統計驗證報告**：提供跨未知颱風驗證（`TyphoonGroupKFold`）之 **機率校準曲線**、**單變量氣象機率曲線**（原生 SVG 繪製）、**XGBoost TreeSHAP 全域權重排行**，以及 4 套採 **颱風群聚穩健標準誤（Clustered SE）** 的羅吉斯迴歸顯著性檢定表。
- **雙推論介面（Web UI + CLI + REST API）**：支援 FastAPI 網頁工作台、REST API 串接及命令列獨立推論。

---

## 系統架構

本專案採用模組化分層設計，切分為四大職責獨立的子系統（各子系統詳細設計文件見 [`docs/`](docs/)）：

```mermaid
flowchart TB
    subgraph CLIENT["使用端"]
        WEB["瀏覽器互動工作台\napp/static/index.html + taiwan_map.json"]
        CLI["命令列推論介面\npython -m src.models.predict"]
    end

    subgraph SERVICE["推論與 API 服務層"]
        API["FastAPI 應用程式 (app/main.py)\nGZip / 安全標頭 / lifespan 預熱"]
        PRED["TyphoonDayOffPredictor (src/models/predict.py)\n預初始化 TreeExplainer + 四層預設補值 + 歷史重播"]
    end

    subgraph MODEL["特徵工程與雙模型訓練層"]
        FE["特徵工程 (src/features/build_features.py)\n法定風雨比率 / 政治任期 / 五大分區控制"]
        TRAIN["雙模型訓練與評估 (src/models/train.py, evaluate.py)\nStatsmodels Clustered-SE Logit + Calibrated XGBoost"]
    end

    subgraph ETL["官方資料 ETL 與驗證層"]
        PIPE["多源資料抓取與合併 (src/etl/*.py)\nSchema 驗證與縣市標準化 (src/utils/*.py)"]
    end

    subgraph DATA["官方資料來源與分層檔案儲存"]
        EXT["CWA 颱風資料庫 (TDB) / CODiS 測站觀測\n人事行政總處 (DGPA) / 辦公日曆 / CEC & 監察院獻金"]
        STORE["分層儲存：configs/ · data/raw · interim · processed\n模型與報表：outputs/models · reports · figures"]
    end

    WEB <-->|"REST JSON"| API
    API --> PRED
    CLI --> PRED
    EXT --> PIPE --> STORE
    STORE --> FE --> TRAIN --> STORE
    PRED -->|"唯讀載入模型與歷史資料"| STORE
```

### 子系統技術文件
- [系統 1：官方資料 ETL 與 Schema 治理管線](docs/01_etl_data_pipeline.md)（`configs/`, `src/utils/`, `src/etl/`）
- [系統 2：特徵工程、雙模型訓練與可解釋性評估](docs/02_features_and_ml_modeling.md)（`src/features/`, `src/models/train.py`, `src/models/evaluate.py`）
- [系統 3：即時推論引擎與 FastAPI 後端服務](docs/03_inference_and_fastapi_backend.md)（`src/models/predict.py`, `app/main.py`）
- [系統 4：台灣 22 縣市互動海圖與原生 SVG 前端](docs/04_interactive_map_frontend.md)（`app/static/index.html`, `app/static/taiwan_map.json`）

---

## 資料範圍與方法論

### 1. 資料來源與涵蓋規模
- **樣本單位**：以「陸上颱風警報有效日期 (`date`) × 標準化 22 縣市 (`county`) × 颱風名稱 (`typhoon_name`)」為主鍵（共 **1,474 筆**，時間涵蓋 `2018-07-09` 至 `2025-11-12`）。
- **目標變數 (`is_holiday`)**：來自行政院人事行政總處歷史公告（`uid=374`）。全縣市停止上班上課（含下午／晚上起停班停課，及例假日達停班課標準）標記為 `1`（**338 筆，22.93%**）；正常上班上課、僅停課或僅部分鄉鎮區停班課標記為 `0`（**1,136 筆，77.07%**）。解析規則自動斷句並剔除「明天／明日」隔日公告子句，防止標籤錯置。
- **多測站氣象聚合**：自中央氣象署 CODiS 取得全台 42,797 筆局屬地面站（`46xxxx`）、自動氣象站（`C0xxxx`）與自動雨量站（`C1xxxx`）日觀測資料：
  - 自動雨量站無風速儀器，強制不參與風速計算，避免補 0 稀釋。
  - **高海拔風速濾波**：平均風速與最大陣風聚合排除海拔 `>= 500 m` 之高山無人稜線測站（如玉山風口、奇萊稜線），以反映平地通勤體感；降雨量則保留全縣平地與山區所有有效測站。
- **法定基準比率轉換**：將風雨觀測依《天然災害停止上班及上課作業辦法》轉換為「相對各縣市法定基準比率 × 100」（平地與山區分列者取算術平均，如南投 `275 mm`；基隆市依歷史覆寫於 `2026-04-24` 前採 `350 mm`、修法後採 `200 mm`；平均風基準 7 級 `13.9 m/s`，最大陣風基準 10 級 `24.5 m/s`）。
- **政治背景與日曆控制**：整合中選會 2014–2026 年 73 筆縣市首長任期（含年中補選、代理與政黨異動切分）、監察院政治獻金企業捐贈比率、政府辦公日曆表與台灣五大地理分區虛擬變數。所有資料均經 [`configs/data_schemas.yaml`](configs/data_schemas.yaml) 驗證，不以隨機假資料填補未取得之靜態檔案。

### 2. 防資料洩漏與共線性把關
- **跨未知颱風分組驗證（`StratifiedGroupKFold`）**：以 `typhoon_id` 為分組鍵進行 5 折交叉驗證，確保同一場颱風的不同日期與縣市不會同時出現在訓練集與驗證集。
- **特徵篩選與 VIF 控制**：訓練特徵排除容易讓樹模型記憶特定日期的 `days_to_election` 與高度共線的 `max_rain_ratio`（仍保留於資料表供診斷查閱）；全部 14 維活躍特徵最大 `VIF = 3.035`（均 `< 5.0`）。
- **無權重自然校準（Unweighted Log-Loss）**：XGBoost 與 Sklearn Logistic 皆採無權重損失函數（`scale_pos_weight=1.0`, `class_weight=None`），避免人為放大少數類權重造成預測機率系統性高估。

---

## 模型架構與實測結果

### 雙軌 5-Fold 交叉驗證績效（1,474 筆真實樣本）

| 模型 | 驗證方式 | ROC-AUC | PR-AUC | Brier Score | Accuracy | Precision | Recall | F1 (@0.5) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost（主模型）** | **`TyphoonGroupKFold`（跨未知颱風）** | **0.8666** | **0.7057** | **0.1126** | 84.67% | 0.7373 | 0.5148 | 0.6063 |
| XGBoost（主模型） | `StratifiedKFold`（隨機分層對照） | 0.8935 | 0.7425 | 0.1028 | 85.75% | 0.7481 | 0.5710 | 0.6477 |
| Sklearn Logistic | `TyphoonGroupKFold`（跨未知颱風） | 0.8518 | 0.7074 | 0.1143 | 84.67% | 0.7500 | 0.4970 | 0.5979 |
| Sklearn Logistic | `StratifiedKFold`（隨機分層對照） | 0.8712 | 0.7289 | 0.1086 | 85.48% | 0.7719 | 0.5207 | 0.6219 |

### 跨未知颱風機率校準表現（XGBoost）

| 模型預測區間 | 樣本數 | 模型平均預測機率 | 歷史實際放假比例 |
| --- | ---: | ---: | ---: |
| `0–20%` | 980 | 6.4% | 7.4% |
| `20–40%` | 196 | 29.0% | 33.7% |
| `40–60%` | 113 | 49.5% | 49.6% |
| `60–80%` | 96 | 69.8% | 66.7% |
| `80–100%` | 89 | 89.6% | 88.8% |

### 主要決策因子權重（TreeSHAP 全域佔比 vs. 颱風群聚標準誤 Logit）

三大氣象專業指標合計貢獻 **66.26%** 的總決策權重，且在全模型中均達高度統計顯著：

| 排名 | 特徵 | SHAP 權重佔比 | Logit 勝算比 $\exp(B)$ | 群聚 $p$ 值 | VIF |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 最大陣風比標準 (`max_gust_ratio`) | **29.43%** | 1.024 | `<0.001 ***` | 2.085 |
| 2 | 平均降雨量比標準 (`avg_rain_ratio`) | **28.30%** | 1.075 | `<0.001 ***` | 1.276 |
| 3 | 平均風力比標準 (`avg_wind_ratio`) | **8.53%** | 1.024 | `0.002 **` | 3.000 |
| 4 | 女性首長 (`mayor_gender_female`) | **6.30%** | 1.607 | `0.070 †` | 2.454 |
| 5 | 當日是否例假日 (`is_weekend_or_holiday`) | **5.97%** | 0.350 | `0.028 *` | 1.033 |
| 6 | 企業政治獻金比率 (`corp_donation_ratio`) | **5.48%** | 0.994 | `0.242` | 1.193 |
| 7 | 南部縣市相對北部 (`region_south`) | **4.24%** | 2.222 | `0.078 †` | 2.172 |
| 8 | 首長當下年齡 (`mayor_age`) | **4.20%** | 1.023 | `0.034 *` | 1.282 |
| 9 | 現任經歷比率 (`tenure_ratio`) | **3.67%** | 1.010 | `0.490` | 3.018 |
| 10 | 國民黨籍首長 (`is_kmt`) | **2.20%** | 0.688 | `0.054 †` | 1.860 |

> 完整 14 維特徵權重與分情境（未達法定門檻 vs. 已達法定門檻）迴歸結果詳見 [`outputs/reports/logistic_weights.csv`](outputs/reports/logistic_weights.csv) 與 [`docs/02_features_and_ml_modeling.md`](docs/02_features_and_ml_modeling.md)。

---

## 技術棧與專案目錄

- **核心語言與資料處理**：Python 3.11+、`pandas`、`numpy`、`requests`、`beautifulsoup4`、`lxml`、`pyyaml`、`python-dotenv`
- **統計與機器學習**：`statsmodels`、`scikit-learn`、`xgboost`、`shap`、`joblib`、`matplotlib`
- **後端與前端**：`FastAPI`、`Uvicorn`、`Pydantic`；零建置原生 HTML5 / CSS3 / Vanilla JS / Inline SVG（26.3 KB 預編譯台灣向量地圖 `taiwan_map.json`）
- **測試與 CI**：`pytest`、`httpx`、GitHub Actions（Python 3.11 / 3.13 自動驗證，共 84 項自動化測試）

```text
typhoon-dayoff-predictor/
├── .github/workflows/ci.yml        # GitHub Actions 自動化測試工作流
├── configs/                        # 22 縣市法定門檻、生活圈鄰縣、執行範圍與資料 Schema
├── data/
│   ├── templates/                  # 靜態官方資料標準 CSV 範本與填報指南
│   ├── raw/                        # 外部資料快取層（CODiS 原始大檔已列於 .gitignore）
│   ├── interim/                    # 清洗後陸警、氣象、停班課與日曆中繼表
│   └── processed/                  # 合併主表、特徵表與資料品質稽核報表
├── docs/                           # 四大子系統深度技術文件
├── outputs/
│   ├── models/                     # 序列化 XGBoost / Logistic 管線、預設值與模型元資料
│   ├── reports/                    # 迴歸權重、SHAP 重要度、VIF 與訓練摘要報表
│   └── figures/                    # 離線產出之統計視覺化圖檔
├── src/
│   ├── utils/                      # 縣市正規化、設定載入、Schema 驗證、共用 HTTP 重試
│   ├── etl/                        # CWA / DGPA / 日曆 / 首長獻金抓取與主表合併
│   ├── features/                   # 法定風雨比與衍生特徵工程
│   └── models/                     # 評估工具、雙模型訓練與即時推論引擎
├── app/
│   ├── main.py                     # FastAPI REST API 與靜態資源服務
│   └── static/                     # 原生互動海圖前端 (index.html, taiwan_map.json)
└── tests/                          # 8 支 pytest 單元與整合測試（84 項案例）
```

---

## 快速開始（Quick Start）

### 1. 建立虛擬環境並安裝依賴
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
# 或使用完整鎖定版本重現環境：
# pip install -r requirements-lock.txt
```

如需使用中央氣象署 OpenData 客戶端（`CWAOpenDataClient`），請複製 `.env.example` 為 `.env` 並填入授權碼：
```bash
cp .env.example .env
# 編輯 .env 設定 CWA_API_KEY
```

### 2. 啟動互動海圖網頁應用
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8088
```
啟動後開啟瀏覽器前往 `http://127.0.0.1:8088/` 即可使用全台互動試算、23 場歷史颱風重播與決策因子檢驗報告。

### 3. 命令列推論（CLI）
只需提供 4 個核心預報參數（縣市、24h 平均雨量、平均風速、最大陣風），其餘首長背景、分區與日曆變數會自動依該縣市現任資料與日期補齊：
```bash
python -m src.models.predict \
  --county 臺南市 \
  --avg-rain 145 \
  --avg-wind 11.4 \
  --max-gust 26.8
```
亦支援選填覆寫（`--date`、`--party`、`--gender`、`--age`、`--tenure-ratio`、`--corp-donation-ratio`、`--weekend`、`--json`）。

### 4. 執行測試與重新訓練
```bash
# 執行全部 84 項自動化單元與 API 整合測試
pytest -v

# 依既有主資料表重跑特徵工程與雙模型訓練
python -m src.features.build_features
python -m src.models.train
```

---

## REST API 端點速查

| Method | Path | 說明 |
| --- | --- | --- |
| `GET` | `/` | 回傳前端互動海圖單頁應用 |
| `GET` | `/api/health` | 服務健康檢查與活躍特徵清單 |
| `GET` | `/api/counties` | 取得全台 22 縣市法定門檻與現任首長預設值 |
| `GET` | `/api/county-defaults/{county}` | 查詢單一縣市法定門檻與預設背景（支援「台／臺」正規化） |
| `POST` | `/api/predict` | 輸入預報風雨與選填參數，回傳放假機率、法定檢核與 TreeSHAP 拆解 |
| `GET` | `/api/model-insights` | 取得跨颱風驗證指標、校準曲線、全域 SHAP 與 4 套群聚標準誤 Logit 表 |
| `GET` | `/api/typhoons` | 列出 23 場歷史陸上颱風警報摘要 |
| `GET` | `/api/typhoons/{typhoon_id}?obs_date=...` | 取得單場颱風指定日期之 22 縣市實測與預測重播 |

完整請求／回應欄位規格與驗證邊界請參閱 [`docs/03_inference_and_fastapi_backend.md`](docs/03_inference_and_fastapi_backend.md)。

---

## 資料邊界與免責聲明

1. **觀測訓練與預報推論口徑差異**：歷史模型以中央氣象署 CODiS 事後整日實測資料訓練，線上推論則接收決策前夕預報值；若颱風路徑臨時轉向或減速，實際風雨可能與預報存在落差。
2. **預留擴充之靜態特徵**：系統已完整實作前次陸警災損（Lag-1 防洩漏對齊）與前一年縣市社經 5 項指標之 Schema 與合併管線（範本位於 [`data/templates/`](data/templates/)），待匯入對應官方統計檔後即可直接納入重訓。
3. **免責聲明**：本專案之統計結果與放假機率僅供資料科學研究與決策分析參考，實際是否停止上班上課仍以各縣市政府及行政院人事行政總處正式公告為準。
