# 靜態資料 CSV 範本填寫與驗證說明

本資料夾收錄所有無法完全透過單一公開 REST API 穩定取得之歷史靜態資料表頭範本。
**請勿使用隨機產生的假資料填入正式資料夾**；實際蒐集完成之檔案請複製至 `data/raw/static_manual/`（移除 `_template` 後綴），並執行 Schema 驗證工具檢查格式與值域：

```powershell
python -m src.utils.schema_validator --schema mayors_politics --file data/raw/static_manual/mayors_politics.csv
```

## 各範本欄位與官方來源說明

### 1. `typhoon_land_warnings_template.csv`
- **用途**：定義分析主鍵骨幹（僅收錄曾發布**陸上颱風警報**之日期）。
- **官方來源**：中央氣象署颱風資料庫 (TDB) `https://rdc28.cwa.gov.tw/TDB/`
- **注意**：`typhoon_id` 為 6 碼數字（`YYYYNN`）；同一年多日陸警請逐日展開為多列。

### 2. `mayors_politics_template.csv`
- **用途**：縣市首長政黨、性別、生日（計算當下年紀）、任期與政治獻金企業關聯程度。
- **官方來源**：
  - 首長任期與基本資料：中選會選舉資料庫 `https://db.cec.gov.tw/`
  - 政治獻金：監察院政治獻金公開查閱平臺 `https://ardata.cy.gov.tw/`
- **注意**：
  - `mayor_party` 允許值：`中國國民黨`、`民主進步黨`、`台灣民眾黨`、`無黨籍`、`其他`。
  - `corp_donation_ratio = (corp_donation_income_twd / total_donation_income_twd) * 100`。若為代理首長或當屆總收入為 0，請留空（`NaN`），勿填假數字。

### 3. `disaster_history_template.csv`
- **用途**：記錄各次陸警颱風在各縣市的實際災損，合併管線會自動依 `warning_end_date` 排序並錯位一期（lag-1），對齊為下一次陸警颱風的 `prev_casualties` 與 `prev_agri_loss`。
- **官方來源**：
  - 傷亡失蹤：NCDR 全球災害事件簿 `https://den.ncdr.nat.gov.tw/`、消防署／全民防災 e 點通 `https://bear.emic.gov.tw/`
  - 農作物損失：農業部農業統計資料查詢 `https://agrstat.moa.gov.tw/`
- **注意**：
  - `agri_crop_loss_10m_twd` 僅計算「**農作物**」損失，且單位為 **千萬元**（例如 1,500 萬元請填 `1.5`）。
  - 須多收錄 MVP 起始年份前最近 1 次陸警颱風的災損，以確保第一個目標颱風的 `prev_*` 特徵不為空。

### 4. `county_socioecon_template.csv`
- **用途**：各縣市年度社經控制變項，合併時會以「決策年 - 1」之數值對齊。
- **官方來源**：行政院主計總處「縣市重要統計指標查詢系統」`https://statdb.dgbas.gov.tw/`
- **注意單位**：
  - `social_increase_rate`（社會增加率）為 **千分比（‰）**。
  - `dependency_ratio`、`unemployment_rate`、`service_sector_rate`、`college_edu_rate` 皆為 **百分比（%）**。
  - 若目標範圍為 2021–2025，須涵蓋 `2020–2024` 五年之社經統計。
