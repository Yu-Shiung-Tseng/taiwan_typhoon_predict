# 台灣各縣市颱風假決策分析與預測系統 (Taiwan Typhoon Day-Off Predictor)

整合 **2018–2025 年全台 22 縣市、23 個陸上颱風警報（共 67 個陸警日、1,474 筆真實縣市日樣本）** 之中央氣象署多測站觀測資料、行政院人事行政總處歷史停班課公告、中選會歷屆縣市首長名單與監察院公開政治獻金資料，完成兩大核心任務：

1. **決策因子權重分析**：以 Logistic Regression（`statsmodels` 輸出係數 `B`、`p-value`、勝算比 `Exp(B)` 與法定門檻分流模型）搭配 XGBoost + TreeSHAP，量化並解釋「氣象專業數據」與「首長政治選舉考量」對宣布停班停課的實際影響。
2. **即時放假機率預測與互動網站**：支援 CLI 與編輯式設計（Editorial Design）極簡 Web 介面；僅需輸入縣市與 3 項預報風雨（雨量、均風、陣風），首長與政黨參數留空將自動套用現任公開資料，即時輸出放假機率、**法定門檻對照尺**與前三大 SHAP 關鍵因子拆解。

> **理論參考**：陳智昆（2024）。〈颱風假決策之研究：影響縣市首長決定停班與停課的因素〉，《公共行政學報》，第 66 期，頁 43–82。

---

## 核心實證表現（2018–2025 全台 22 縣市真實資料）

| 指標 | 數值 |
| --- | --- |
| 真實歷史樣本數 | **1,474 筆**（22 縣市 × 67 個陸警日，歷史放假比例 `22.93%`） |
| XGBoost 5-Fold Stratified ROC-AUC | **0.9206**（整體準確率 `86.4%`） |
| XGBoost 跨未知颱風分組驗證 ROC-AUC | **0.8557** |
| 全體 Logistic Regression Nagelkerke $R^2$ | **0.4822**（顯著正向：平均雨量比、平均風力比、最大陣風比、女性首長；顯著負向：國民黨籍首長） |

> 本專案嚴格遵守資料真實性原則：**絕不使用隨機假資料混充真實數據**；尚未蒐集官方檔之歷史農損／傷亡與縣市社經欄位保留標準 CSV 範本（`data/templates/`）與合法 `NaN`。

---

## 快速啟動（Clone 後即可直接執行網站）

專案已附帶輕量訓練完成之模型與統計報告（`outputs/`），Clone 後不需重新下載氣象站原始快取即可直接啟動互動網站：

```powershell
# 1. 建立虛擬環境並安裝相依套件（建議 Python 3.11–3.13）
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 啟動互動預測網站（開啟 http://127.0.0.1:8088）
uvicorn app.main:app --host 127.0.0.1 --port 8088

# 3. 或使用命令列即時預測（僅縣市與 3 項風雨為必填，其餘皆選填）
python -m src.models.predict --county 臺南市 --avg-rain 210 --avg-wind 12.5 --max-gust 27.0
```

執行完整單元與 API 測試（共 81 項測試）：

```powershell
pytest
```

---

## 專案架構

```text
taiwan_typhoon_predict/
├── app/                     # FastAPI Web API 與 Editorial Design 互動預測前端 (app/static/index.html)
├── configs/                 # 全台 22 縣市法定風雨基準（含 2026-04-24 修法沿革）、共同生活圈、管線與 Schema 設定
├── data/
│   ├── templates/           # 靜態資料標準 CSV 範本與欄位說明
│   ├── raw/static_manual/   # 經 Schema 驗證之 2014–2026 縣市首長與監察院政治獻金檔
│   └── processed/           # 合併與特徵工程後之 1,474 筆真實資料集
├── src/
│   ├── utils/               # 設定載入、縣市名標準化、Schema 驗證
│   ├── etl/                 # CWA TDB、CODiS 多測站年度聚合、人事總處解析、辦公日曆與首長資料建置
│   ├── features/            # 法定基準比率轉換與衍生特徵工程
│   └── models/              # Logistic Regression (Exp(B))、XGBoost + TreeSHAP 訓練、評估與推論 CLI
├── outputs/                 # 序列化模型、統計檢定權重表、評估報告與 SHAP 視覺化圖表
├── tests/                   # 81 項單元與 API 整合測試（僅此處使用 Mock Data）
├── PRODUCT.md               # 產品脈絡與無障礙規格（Impeccable）
└── DESIGN.md                # Editorial Design 設計系統規格與 Token 定義（Impeccable）
```

---

## 完整重跑 ETL 與訓練管線（選用）

若需重新從官方來源抓取氣象與停班課紀錄，請先建立 `.env`（切勿提交至版控）：

```powershell
Copy-Item .env.example .env
# 編輯 .env，填入 CWA_API_KEY

# Phase 2: ETL 抓取與合併
python -m src.etl.fetch_typhoon_list
python -m src.etl.fetch_calendar
python -m src.etl.fetch_dgpa_holidays
python -m src.etl.fetch_cwa_weather
python -m src.etl.build_mayors_politics
python -m src.etl.merge_dataset

# Phase 3: 特徵工程與模型訓練
python -m src.features.build_features
python -m src.models.train
```

---

## 開發與設計規範

- **安全性**：外部 API 金鑰一律透過 `.env` 載入，`.gitignore` 已排除 `.env` 與 5 GB 以上原始氣象站快取。
- **前端設計系統**：導入 [Impeccable](https://github.com/pbakaus/impeccable) 與嚴格編輯式設計（Editorial Design），無卡片堆疊與無意義裝飾，可用 `npx impeccable detect app/static/index.html` 持續驗證設計品質。
- **免責聲明**：預測機率係依歷史觀測與公告推估，實際是否停止上班上課一律以行政院人事行政總處官方公告為準。
