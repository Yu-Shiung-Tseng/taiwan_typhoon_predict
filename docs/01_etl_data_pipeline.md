# 系統 1：官方真實資料 ETL 與 Schema 治理管線（`configs/`, `src/utils/`, `src/etl/`）

> 本文件為「台灣各縣市颱風假決策分析與預測系統」四大子系統之第一篇深度技術規格，完全基於專案實際原始碼、設定檔與產出稽核報告整理，無任何推估或虛構實作。

---

## 1. 系統目標與核心設計原則

本子系統負責從中央氣象署（CWA）、行政院人事行政總處（DGPA）、政府行政機關辦公日曆表、中央選舉委員會（CEC）與監察院政治獻金開放資料，建立可重現、零假資料混充、具防資料洩漏（Anti-Leakage）機制的標準化縣市日（`date × county × typhoon_name`）主資料表。

核心工程原則：
1. **資料真實性與 Schema 契約**：所有靜態表與中繼資料皆以 [`configs/data_schemas.yaml`](../configs/data_schemas.yaml) 定義主鍵、型別、值域、允許枚舉值與正則規則，並透過 [`src/utils/schema_validator.py`](../src/utils/schema_validator.py) 強制驗證。尚未取得真實官方檔之靜態來源（前次災損 `disaster_history.csv`、縣市社經 `county_socioecon.csv`）保留合法缺值（`NaN`），絕不注入隨機假資料。
2. **行政區名稱單一標準化**：台灣官方文書混用「台／臺」與簡稱，[`src/utils/county_normalizer.py`](../src/utils/county_normalizer.py) 統一收斂為 22 縣市正體「臺」標準名稱，並主動拒絕具歧義之簡稱（如 `"新竹"`、`"嘉義"`、舊制 `"台北縣"`）。
3. **時間點敏感的法定基準**：[`configs/county_thresholds.yaml`](../configs/county_thresholds.yaml) 完整收錄《天然災害停止上班及上課作業辦法》22 縣市平地／山區雨量門檻與 7 級平均風（`13.9 m/s`）／10 級陣風（`24.5 m/s`）標準，並透過 `historical_overrides` 處理 2026-04-24 基隆市雨量門檻由 `350 mm` 下修為 `200 mm` 的歷史法規版本切換。
4. **本地磁碟快取優先**：所有外部爬蟲預設啟用本地快取（`use_cache=True`），支援 `--no-cache` 強制重抓，確保重跑 ETL 時不重複對政府站點施壓且可離線重現。

---

## 2. ETL 端到端資料流向圖（Data Flow）

```mermaid
flowchart TD
    subgraph EXT["外部真實資料來源"]
        S1["CWA 颱風資料庫 TDB\n(warning_typhoon_list / typhoon_detail)"]
        S2["CWA CODiS 氣候資料服務\n(station_list / report_month 年度批次)"]
        S3["人事行政總處 DGPA\n(informationlist?uid=374 + nds.html)"]
        S4["台灣辦公日曆表鏡像\n(jsDelivr TaiwanCalendar / data.gov.tw #14718)"]
        S5["監察院政治獻金開放鏡像\n(lydata.ronny-s3.click/incomes.csv)"]
        S6["CEC 2014-2026 首長名錄\n(內建驗證清單 73 筆任期)"]
        S7["選用靜態官方 CSV\n(disaster_history / county_socioecon)"]
    end

    subgraph RAW["本地原始快取層 (data/raw/)"]
        R1["cwa_weather/tdb/\nJSON + detail_*.html"]
        R2["cwa_weather/codis_yearly/\n5,012 檔 JSON (~5.13 GB, gitignored)"]
        R3["dgpa_holidays/\n索引 JSON + 歷史 HTML"]
        R4["calendar/\ntaiwan_calendar_YYYY.json"]
        R5["static_manual/\ncontrol_yuan_mayors_donations.json\nmayors_politics.csv (73 列)"]
    end

    subgraph ETL["ETL 模組層 (src/etl/)"]
        E1["fetch_typhoon_list.py\n過濾純海警、展開陸警日"]
        E2["fetch_cwa_weather.py\n多執行緒拉取 + Sentinel 清洗\n+ 風速海拔 <500m 濾波聚合"]
        E3["fetch_dgpa_holidays.py\n民國轉西元 + 斷句剔除明日\n+ 全縣停班課正規狀態機"]
        E4["fetch_calendar.py\n例假日／補班日對照"]
        E5["build_mayors_politics.py\n串流聚合企業獻金比率"]
        E6["merge_dataset.py\n主鍵展開 + 任期區間 Join\n+ Lag-1 災損防洩漏對齊"]
    end

    subgraph INT["中繼標準表 (data/interim/)"]
        I1["typhoon_land_warnings.csv (67 列)\ntyphoon_land_summary.csv (23 列)"]
        I2["weather_station_daily.csv (42,797 列)\nweather_county_daily.csv (1,474 列)"]
        I3["dgpa_holidays.csv (1,474 列)\ndgpa_review.csv (1,474 列)"]
        I4["taiwan_calendar.csv (2,922 列)"]
    end

    subgraph PROC["主資料產出層 (data/processed/)"]
        P1["merged_dataset.csv\n(1,474 列 × 38 欄)"]
        P2["merge_audit_report.json\n(主鍵唯一性與各欄缺值稽核)"]
    end

    S1 --> R1 --> E1 --> I1
    S2 --> R2 --> E2 --> I2
    I1 --> E2
    S3 --> R3 --> E3 --> I3
    I1 --> E3
    S4 --> R4 --> E4 --> I4
    S5 --> R5 --> E5
    S6 --> E5
    I1 --> E6
    I2 --> E6
    I3 --> E6
    I4 --> E6
    R5 --> E6
    S7 -. "⚠️ 目前尚未匯入真實檔\n保留合法 NaN" .-> E6
    E6 --> P1
    E6 --> P2
```

---

## 3. 資料來源、認證、快取與抓取機制總表

| 資料來源 | 對應程式碼 | 目標 URL / 路徑 | 認證方式 | 取得方式與頻率 | 本地快取位置 | 速率限制 / 重試機制 |
| --- | --- | --- | --- | --- | --- | --- |
| 中央氣象署颱風資料庫 (TDB) | `src/etl/fetch_typhoon_list.py` | `https://rdc28.cwa.gov.tw/TDB/public/warning_typhoon_list/get_warning_typhoon` 與 `/typhoon_detail` | 免金鑰（需 `Referer` 與 `X-Requested-With` Header） | 手動執行 CLI 離線批次 | `data/raw/cwa_weather/tdb/` | `HTTP_RATE_LIMIT_SECONDS` 預設 `0.4s`；共用 `build_retry_session`（3 次退避重試 `429/5xx`） |
| 中央氣象署 CODiS 測站觀測 | `src/etl/fetch_cwa_weather.py` | `https://codis.cwa.gov.tw/api/station_list` 與 `/api/station`（`type=report_month`） | 免金鑰（需瀏覽器 `User-Agent` 與 `Referer`） | 手動執行 CLI 離線批次（按測站×年份整年打包） | `data/raw/cwa_weather/codis_yearly/`（5,012 檔，5.13 GB） | `ThreadPoolExecutor(max_workers=6)`、`rate_limit_sec=0.08s`、**具 3 次指數退避重試** (`0.8 * 2^attempt` + `429/503` 偵測) |
| 中央氣象署 OpenData REST API | `src/etl/fetch_cwa_weather.py` (`CWAOpenDataClient`) | `https://opendata.cwa.gov.tw/api/v1/rest/datastore/{O-A0001-001,O-A0002-001,O-A0003-001,W-C0034-001}` | `.env` 讀取 `CWA_API_KEY`（拒絕佔位字元） | ⚠️ **客戶端已實作，但尚未接入排程或 Web 即時路由** | 無（即時 API） | `timeout=30s`；共用 `build_retry_session`（3 次退避重試 `429/5xx`） |
| 人事行政總處歷史停班課公告 | `src/etl/fetch_dgpa_holidays.py` | `https://www.dgpa.gov.tw/informationlist?uid=374` 及各日 `nds.html` / 舊版 `.html` | 免金鑰 | 手動執行 CLI 離線批次 | `data/raw/dgpa_holidays/` | `rate_limit_sec=0.4s`；共用 `build_retry_session`（3 次退避重試 `429/5xx`） |
| 政府行政機關辦公日曆表 | `src/etl/fetch_calendar.py` | `https://cdn.jsdelivr.net/gh/ruyut/TaiwanCalendar/data/{year}.json`（`data.gov.tw #14718` 鏡像） | 免金鑰 | 手動執行 CLI 按年批次（2018–2025 共 2,922 日） | `data/raw/calendar/` | 共用 `build_retry_session`（3 次退避重試 `429/5xx`） |
| 監察院政治獻金收支明細 | `src/etl/build_mayors_politics.py` | `https://lydata.ronny-s3.click/incomes.csv`（監察院 `ardata.cy.gov.tw` 開放資料鏡像） | 免金鑰 | 手動執行 CLI 串流下載並逐列聚合 | `data/raw/static_manual/control_yuan_mayors_donations.json` | 單次串流請求 (`timeout=120s`)；共用 `build_retry_session`（3 次退避重試 `429/5xx`） |
| 歷屆縣市首長名錄 (2014–2026) | `src/etl/build_mayors_politics.py` | 程式碼常數 `MAYOR_TERMS_2018_2026`（整理自 CEC `db.cec.gov.tw`） | 無 | 隨程式碼維護（73 筆任期紀錄） | 輸出至 `data/raw/static_manual/mayors_politics.csv` | 產出後自動通過 `validate_csv_file` 驗證 |
| 歷史災害與農損 (`disaster_history.csv`) | `src/etl/merge_dataset.py` | `data/raw/static_manual/disaster_history.csv`（範本：`data/templates/disaster_history_template.csv`） | 本地靜態檔案 | ⚠️ **目前尚未放入真實資料檔** | N/A | 合併時自動跳過並於稽核報告記錄 `false` |
| 縣市年度社經指標 (`county_socioecon.csv`) | `src/etl/merge_dataset.py` | `data/raw/static_manual/county_socioecon.csv`（範本：`data/templates/county_socioecon_template.csv`） | 本地靜態檔案 | ⚠️ **目前尚未放入真實資料檔** | N/A | 合併時自動跳過並於稽核報告記錄 `false` |

---

## 4. 核心設定檔與共用治理模組詳解

### 4.1 設定檔（`configs/`）
- **`configs/pipeline_config.yaml`**：
  - 定義主鍵 `[date, county, typhoon_name]` 與四組可切換執行範圍：`mvp`（臺南市 2021–2025）、`national_5yr`（22 縣市 2021–2025）、**`national_8yr`（目前預設：22 縣市 2018–2025）**、`national_15yr`（22 縣市 2011–2025）。
  - 設定台灣地方選舉日（2010 至 2030）供計算選舉周期。
  - 定義測站分類與聚合參數：`wind_max_altitude_m: 500.0`、缺值標記清單（`""`, `"-"`, `"/"`, `"X"`, `"V"`, `"..."`, `"-99"`, `"-999"`）及微量降雨 `"T"` 轉 `0.0 mm`。
- **`configs/county_thresholds.yaml`**：
  - 收錄 22 縣市分區（北部／中部／南部／東部／離島）、`plain_mm`、`mountain_mm` 與 `effective_rain_threshold_mm`。若某縣市分平地與山區（如南投縣 `350` / `200` mm），依陳智昆（2024）取算術平均 `275.0 mm`。
  - 基隆市具 `historical_overrides`：`2010-01-01` 至 `2026-04-23` 維持 `350 mm`，`2026-04-24` 起適用修法後 `200 mm`。
- **`configs/county_neighbors.yaml`**：
  - 定義 7 大共同生活圈與各縣市相鄰縣市對照表。注意 `澎湖縣` 對照 `[雲林縣, 嘉義縣, 臺南市, 高雄市]`，而 **`金門縣: []`、`連江縣: []`**（因此在 67 個陸警日中，此二離島之 `neighbor_holiday_flag` 為 `NaN`，合計 134 筆）。
- **`configs/data_schemas.yaml`**：
  - 定義 5 張表的資料契約：`typhoon_land_warnings`、`mayors_politics`、`disaster_history`、`county_socioecon`、`dgpa_holidays`。

### 4.2 共用工具（`src/utils/`）
- **`src/utils/county_normalizer.py`**：定義 `CANONICAL_COUNTIES`（22 縣市）與 `_EXACT_ALIASES`（含 `"馬祖" -> "連江縣"`、去除結尾 `"政府"`）；若傳入 `"新竹"`、`"嘉義"` 或 `"台北縣"` 直接拋出 `ValueError`。
- **`src/utils/config_loader.py`**：提供 `get_project_root()`、`load_env()`、`get_cwa_api_key()`（驗證拒絕空值與 `CWA-YOUR-AUTHORIZATION-CODE-HERE` 等佔位字串）、YAML 載入與日期敏感的 `get_county_rain_threshold(county, as_of_date=...)`。
- **`src/utils/schema_validator.py`**：實作 `validate_dataframe()`、`validate_csv_file()` 與 CLI 入口（`python -m src.utils.schema_validator --schema <name> --file <path>`），檢查必要欄位、主鍵唯一性、日期 ISO 格式、正則格式（`^\d{6}$`）、數值上下限、允許集合、縣市正規名稱，以及額外業務邏輯（如 `term_end_date >= term_start_date`）。
- **`src/utils/http_client.py`**：提供共用 `build_retry_session()` 工廠，掛載 `HTTPAdapter(max_retries=Retry(total=3, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504)))`，供所有 ETL 爬蟲與 `CWAOpenDataClient` 統一抵禦暫時性網路抖動與政府站點限流。

---

## 5. 各 ETL 腳本演算法與清洗邏輯

### 5.1 陸上颱風警報清單（`src/etl/fetch_typhoon_list.py`）
1. 向 `TDB_LIST_URL` 發送 `POST` 取得歷年警報颱風 JSON，依 `start_year`–`end_year` 篩選並排序。
2. 逐一讀取 `TDB_DETAIL_URL?typhoon_id=...` 詳細頁，由 `parse_land_warning_window()` 解析表格中含「發布時間／解除時間」與「陸上」之時間戳；**無陸上警報時間者（純海上警報）直接剔除**。
3. 透過 `expand_date_range()` 將陸警起訖日期含頭尾展開為逐日列表，並以 `validate_dataframe(..., "typhoon_land_warnings")` 驗證後輸出：
   - `data/interim/typhoon_land_warnings.csv`：**67 筆陸警日**（2018-07-09 至 2025-11-12）
   - `data/interim/typhoon_land_summary.csv`：**23 場真實陸警颱風**

### 5.2 多測站氣象聚合與防異常濾波（`src/etl/fetch_cwa_weather.py`）
1. **測站分類（`classify_station_type()`）**：
   - `46xxxx` → `surface_manned`（局屬地面氣象站，具雨量＋風速）
   - `C0xxxx` → `auto_weather`（自動氣象站，具雨量＋風速）
   - `C1xxxx` → `auto_rain`（自動雨量站，**僅具雨量，無風速儀**）
   - 排除農業站（`G2`/`72` 等）與其他非屬三類之專用站。
2. **年度整批查詢與多執行緒加速**：
   - 依目標陸警年份與目標縣市，對每個 `(station_id, year)` 以 `type=report_month` 單次取回整年逐日觀測 JSON，避免按日重複請求。
   - 使用 `concurrent.futures.ThreadPoolExecutor(max_workers=6)` 併行抓取並存入 `data/raw/cwa_weather/codis_yearly/`（5,012 檔，約 5.13 GB，已加入 `.gitignore`）。
3. **CODiS 數值清洗規則（`clean_codis_numeric()`）**：
   - `"T"` / `"t"` 或 CODiS 雨量微量代碼 `-9.8`（僅當 `is_rain=True` 時）→ 轉為 `0.0 mm`。
   - 所有其他負值碼（如 `-9.5` 儀器故障、`-99.7` 缺測、`-999.9`、`-9999.7`）與缺值符號 → 轉為 `NaN`。
   - **自動雨量站防呆**：凡 `station_type == "auto_rain"`（`C1xxxx`），即使 API 回傳欄位也強制設 `avg_wind_ms = NaN`、`max_gust_ms = NaN`，嚴防補 0 稀釋全縣風速。
4. **高海拔風速濾波（`aggregate_station_daily_to_county()`）**：
   - 讀取 `wind_max_altitude_m = 500.0`，**排除海拔 ≥ 500 公尺之高山無人稜線測站**（如玉山風口 3,860m、奇萊稜線 3,344m 等 110 餘座高山站）參與 `avg_wind_ms` 與 `max_gust_ms` 計算；若該縣市當日無 `<500m` 有效風站則安全回退全縣有效風站。
   - **雨量聚合保留全縣平地＋山區所有測站**（`avg_rain_mm` 取有效站平均、`max_rain_mm` 取有效站最大），與法定平地／山區均分雨量基準保持口徑一致。
   - 實測產出：`weather_station_daily.csv`（**42,797 筆測站日觀測**）聚合為 `weather_county_daily.csv`（**1,474 筆縣市日觀測**，0 筆缺值）。

### 5.3 人事行政總處歷史停班課標籤解析（`src/etl/fetch_dgpa_holidays.py`）
1. 爬取 `informationlist?uid=374` 歷史公告清單分頁，以 `parse_roc_date_from_title()` 將標題民國日期（如 `113年7月25日`）轉為西元 ISO 日期，並下載該日對應之 `nds.html`（或舊版公告頁）快取至 `data/raw/dgpa_holidays/`。
2. **規則式狀態機解析（`parse_dgpa_announcement()`）**：
   - 以 `[。；;\n]+` 斷句。
   - **剔除「明天／明日」子句**：DGPA 當日 D 晚間公告常同時宣布 D+1 日放假，必須剔除含 `明天|明日` 之子句，杜絕隔日放假提早一天污染當日標籤。
   - **區分局部停班課與全縣停班課**：含鄉鎮市區、村里或單一學校前綴（如 `那瑪夏區:`、`綠島鄉:`、`部分地區`）不判為全縣放假（`is_holiday = 0`）。
   - **判定 `is_holiday = 1`**：全縣市「停止上班、停止上課」（含下午／晚上起停班停課）或例假日「已達停止上班及上課標準」。
   - **判定 `is_holiday = 0`**：照常上班上課、尚未列入警戒區、僅停止上課（照常上班、停止上課）、未達標準或僅部分區域停班課。
   - 無法匹配任何明確規則者標記 `needs_manual_review = 1` 並寫入 `data/interim/dgpa_review.csv` 供人工覆核。目前 2018–2025 共 **1,474 筆樣本中 `needs_manual_review = 0`**。

### 5.4 辦公日曆、首長任期與政治獻金（`fetch_calendar.py`, `build_mayors_politics.py`）
- **`fetch_calendar.py`**：下載 2018–2025 年共 **2,922 日**台灣官方辦公日曆表（含國定假日與補班日調整），輸出 `data/interim/taiwan_calendar.csv`。
- **`build_mayors_politics.py`**：
  - 以 `requests.get(CONTROL_YUAN_INCOMES_URL, stream=True)` 逐列串流解析監察院 `incomes.csv`，累計各候選人當屆「營利事業捐贈收入」與「政治獻金總收入」，計算 `corp_donation_ratio = (corp / total) * 100`。
  - 結合 73 筆已驗證 2014–2026 首長任期（完整切分柯文哲 2019-08-06 創台灣民眾黨前後政黨別、韓國瑜罷免／楊明州代理／陳其邁補選、林智堅請辭／陳章賢代理、高虹安停職／邱臣遠代理／復職、林姿妙停職／林茂盛代理），輸出並自動驗證 `data/raw/static_manual/mayors_politics.csv`。

### 5.5 多源主資料合併與防洩漏對齊（`src/etl/merge_dataset.py`）
1. 以 `typhoon_land_warnings.csv`（67 日）× 目標縣市（22 縣市）建立笛卡爾骨幹（**1,474 列**），嚴格檢查主鍵 `(date, county, typhoon_name)` 無重複。
2. 左連接 `dgpa_holidays.csv`、`weather_county_daily.csv` 與 `taiwan_calendar.csv`。
3. **`join_mayor_by_term()`**：依 `term_start_date <= date <= term_end_date` 進行任期區間 Join，準確對應 12 月 25 日就職交接與年中代理首長。
4. **`compute_lag1_disaster_memory()`**：依各陸警颱風 `warning_end_date` 嚴格排序，使第 $k$ 場颱風所有日子僅能看見第 $k - 1$ 場已完成陸警之 `prev_casualties` 與 `prev_agri_loss`，杜絕當場颱風事後災損洩漏。
5. **前一年社經指標對齊**：將 `county_socioecon.csv` 之 `year` 加 1 後對應決策年，確保 2024 年颱風僅使用 2023 年統計指標。
6. **鄰近縣市連動特徵（`neighbor_holiday_flag`）**：依 `configs/county_neighbors.yaml` 標記同日是否有任一相鄰縣市放假（僅存於資料集作為進階選配，**預設不進入訓練模型**避免同時決策洩漏）。

---

## 6. 實際產出資料品質稽核（`data/processed/merge_audit_report.json`）

| 稽核項目 | 實測數值 | 說明 |
| --- | --- | --- |
| 總樣本列數 (`total_rows`) | **1,474 列**（× 38 欄） | 22 縣市 × 67 個陸警日（23 場颱風，2018-07-09 ～ 2025-11-12） |
| 主鍵唯一性 (`primary_key_unique`) | `true` | `(date, county, typhoon_name)` 零重複 |
| 目標標籤分布 (`is_holiday`) | `1` = **338 筆（22.93%）**，`0` = **1,136 筆（77.07%）** | 顯著類別不平衡（正負比約 1 : 3.36） |
| 氣象觀測缺值 (`avg_rain_mm` 等 4 欄) | **0 筆**（100% 完整） | 全數取自 CODiS 42,797 筆真實測站觀測 |
| DGPA 公告模糊待覆核數 (`manual_review_flagged`) | **0 筆** | 所有 1,474 筆均明確分類 |
| `birth_date` 缺值 | **13 筆**（0.88%） | 代理文官（陳章賢、林茂盛）公開資料未列確切生日 |
| `corp_donation_ratio` 缺值 | **104 筆**（7.06%） | 2014 屆任期（103 年獻金未在 107–113 開放 CSV 內）及無選舉專戶之代理首長 |
| `neighbor_holiday_flag` 缺值 | **134 筆**（9.09%） | 金門縣、連江縣無陸鄰縣市（2 × 67 = 134） |
| `disaster_history` / `county_socioecon` 載入狀態 | `false` / `false`（各 1,474 筆 `NaN`） | ⚠️ 待後續填入真實官方 CSV，目前維持合法空值 |
