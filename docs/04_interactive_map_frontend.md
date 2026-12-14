# 系統 4：台灣 22 縣市互動海圖與原生 SVG 前端系統（`app/static/index.html`, `app/static/taiwan_map.json`）

> 本文件為「台灣各縣市颱風假決策分析與預測系統」四大子系統之第四篇深度技術規格，涵蓋前端視覺系統、預編譯台灣向量地圖、前端狀態機、原生 SVG 圖表渲染器與實測品質審查。

---

## 1. 系統目標與架構定位

本子系統採用 **零建置工具（No Webpack/Vite）、零第三方 JS/CSS 框架（No React/Tailwind/D3/Chart.js）** 的純原生 HTML5 + CSS3 + Vanilla ES2020 JavaScript + Inline SVG 單頁架構（[`app/static/index.html`](../app/static/index.html)，共 2,584 行），搭配預編譯向量地圖資產 [`app/static/taiwan_map.json`](../app/static/taiwan_map.json)（26.3 KB）。

設計遵循 [`PRODUCT.md`](../PRODUCT.md)、[`DESIGN.md`](../DESIGN.md) 與 [`.impeccable/design.json`](../.impeccable/design.json) 的編輯式設計（Editorial Design）規範：
- **Live-First 零空白狀態**：開啟首頁即以真實案例「2025 丹娜絲颱風 · 臺南市」完成即時試算，並將台灣 22 縣市互動海圖鋪於左半主舞台，消除傳統 AI 表單空殼感。
- **氣象海圖語彙與去 AI 味（Anti-AI-Slop）**：全面禁用漸層背景、霓虹發光、毛玻璃（Glassmorphism）、圓角統計卡片網格與裝飾性圖示；改採台灣氣象海圖色系（海圖淺灰藍 `#edf3f6`、深海墨藍 `#102a3a`、警戒朱紅 `#b5231b`、琥珀警戒 `#9a4d00`）與明確細格線層級。
- **字體系統**：由 Google Fonts CDN 載入 `Noto Sans TC`（正文與標題）與 `IBM Plex Mono`（所有數值搭配 `font-variant-numeric: tabular-nums` 垂直對齊）；離線時優雅降級至系統預設無襯線／等寬字體。

---

## 2. 前端狀態管理與渲染架構圖

```mermaid
flowchart TD
    BOOT["頁面載入 init()\nPromise.all 平行請求 4 支端點"] --> F1["GET /api/counties"]
    BOOT --> F2["GET /api/model-insights"]
    BOOT --> F3["GET /static/taiwan_map.json"]
    BOOT --> F4["GET /api/typhoons"]

    F1 --> ST["全域狀態物件 state\nmode / mapLayer / selectedCounty\ncounties / mapData / insights\ntyphoons / currentReplay / lastPrediction"]
    F2 --> ST
    F3 --> ST
    F4 --> ST

    ST --> MAP["互動台灣海圖 SVG\nbuildTaiwanMap() + updateMapColors()\n22 縣市 evenodd 鏤空 + 3 離島框"]

    ST --> TAB1["分頁 1：全台地圖與即時試算"]
    TAB1 --> M1["模式 A：即時預報試算 (forecast)\n蒲福風級滑桿 + 雨量雙向同步\nschedulePredict (120ms Debounce)\n-> POST /api/predict"]
    TAB1 --> M2["模式 B：23 場歷史颱風重播 (replay)\n切換颱風/日期 -> GET /api/typhoons/{id}\n切換實際公告 vs 模型機率圖層"]

    ST --> TAB2["分頁 2：模型權重與驗證報告"]
    TAB2 --> SVG1["原生 SVG：機率校準曲線\nrenderCalibrationSvg()"]
    TAB2 --> SVG2["原生 SVG：氣象指標機率曲線\nrenderCurvesSvg()"]
    TAB2 --> SHB["SHAP 14 維全域權重長條"]
    TAB2 --> LGT["4 情境群聚標準誤羅吉斯表\nrenderLogitTable()"]
```

---

## 3. 核心視覺元件與互動實作細節

### 3.1 預編譯台灣 22 縣市向量地圖（`app/static/taiwan_map.json` + `buildTaiwanMap()`）
- **資料來源與離線編譯**：源自官方開放拓樸資料 `taiwan-atlas/counties-10t.json`，離線經 Douglas-Peucker 簡化後投影至 `viewBox="0 0 420 560"`，產出僅 **26.3 KB** 之純 JSON 路徑檔，執行期零外部 CDN 地圖依賴。
- **飛地／內包行政區精準鏤空**：新北市包圍臺北市、嘉義縣包圍嘉義市；地圖編譯與 CSS 採 `fill-rule: evenodd` 內環洞挖空並按面積排序渲染，點選任意縣市時以 `selEl.parentNode.appendChild(selEl)` 提升至最頂層，確保 2.3px 選中描邊完整無遮擋。
- **海圖裝飾與離島圖框**：繪製台灣海峽與太平洋經緯線（`22°N–25°N`、`120°E–122°E`，其中 `122°E` 採 `text-anchor="end"` 防止右側截斷），並於左上側繪製虛線離島插圖框（`連江`、`金門`、`澎湖`）。
- **無障礙鍵盤互動**：每個縣市 `<path>` 均配置 `tabindex="0"`、`role="button"`、`aria-label="選擇 {縣市}"`，並監聽 `Enter` 與 `Space` 鍵盤事件觸發 `selectCounty()`。

### 3.2 台灣在地化氣象控制與雙向即時試算（Mode: `forecast`）
- **蒲福風級滑桿對照表**：內建中央氣象署法定蒲福風級映射 `BEAUFORT_AVG`（0–12 級，7 級達標 `13.9 m/s`）與 `BEAUFORT_GUST`（3–15 級，10 級達標 `24.5 m/s`），提供滑桿與精確 `m/s` 數值輸入雙向同步（`nearestBeaufort()`）。
- **雨量分級即時標籤**：`rainGradeLabel()` 依 CWA 標準即時標示 `一般降雨`、`<80` / `大雨 ≥80` / `豪雨 ≥200` / `大豪雨 ≥350` / `超大豪雨 ≥500 mm`，並動態顯示相對當前所選縣市法定門檻之百分比與是否達標。
- **三大真實基準案例快速切換（`BENCHMARK_CASES`）**：
  - `danas_tn`：2025 丹娜絲 · 臺南市（雨 145mm、均風 11.4m/s、陣風 26.8m/s）— 啟動預設
  - `gaemi_kh`：2024 凱米 · 高雄市（雨 315mm、均風 14.8m/s、陣風 32.5m/s）
  - `usagi_tp`：2024 天兔 · 臺北市（雨 28mm、均風 4.6m/s、陣風 13.8m/s）
- **精簡選填覆寫區（`OPT_IDS`）**：前端刻意僅暴露 5 項直觀選填覆寫（`mayorParty`、`mayorGender`、`mayorAge`、`corpDonation`、`weekend`）加上 `targetDate` 與「重設為現任預設」按鈕，並透過 `updateOverrideBadge()` 顯示「已覆寫 N 項」；其餘 `tenure_ratio`、`is_election_period`、`region_*` 由後端自動依縣市與日期推算。
- **防抖機制與剪貼簿摘要**：
  - 滑桿拖動經 `schedulePredict(false)` 實施 **120 ms Debounce**；點選地圖縣市、基準案例或下拉選單則採 `10 ms` 立即觸發。
  - 「複製試算摘要」按鈕使用 `navigator.clipboard.writeText()` 輸出含縣市、日期、校準機率、三項風雨比與前三大因子的純文字簡報，並於 2 秒後自動恢復按鈕狀態。

### 3.3 23 場歷史颱風全台重播（Mode: `replay`）
- 支援切換 2018–2025 年全數 23 場真實陸警颱風及該颱風之每一陸警日期（`replayDateStrip`）。
- 支援於地圖上切換兩層色階（`mapLayer`）：
  1. `actual`：人事行政總處真實公告（朱紅 `#b5231b` = 停班課；淺灰藍 `#dce7ed` = 照常）。
  2. `prob`：XGBoost 校準機率四段色階（`<30%`、`30–59%`、`60–79%`、`≥80%`）。
- 提供 22 縣市排序清單（依「實際停班課優先、再依模型機率降序」），點選任一列同步高亮地圖縣市並顯示原始 DGPA 公告摘錄；亦可按「載入此縣市實測風雨進行情境試算」一鍵帶回即時模擬器進行反事實假設（What-if）調整。

### 3.4 原生 SVG 統計驗證視覺化（Tab 2: `insightsPanel`）
捨棄傳統 Python `matplotlib` 靜態 PNG 嵌圖（避免模糊與風格割裂），全部以原生向量 SVG 依 `/api/model-insights` JSON 即時繪製：
1. **`renderCalibrationSvg()`**：繪製 5 區間「跨未知颱風」模型預測機率 vs. 實際停班課比例折線，並疊加 45° 虛線完美校準基準線與各區間實際百分比標籤。
2. **`renderCurvesSvg()`**：繪製 0%–160% 法定門檻區間下，平均雨量比、最大陣風比與平均風力比三條單變量校準機率曲線，並以垂直朱紅虛線標示 100% 法定門檻。
3. **SHAP 權重與四情境羅吉斯表**：以語意色條分類（深海藍＝氣象、警戒朱紅＝首長政治、琥珀＝例假日、灰藍＝地理分區），並可於 `model_full_available`、`model1_weather_only`、`model6_below_legal_std`、`model7_meets_legal_std` 間即時切換。

---

## 4. 前後端職責切分與非同步錯誤處理

| 面向 | 前端（`app/static/index.html`）職責 | 後端（`app/main.py` + `predict.py`）職責 |
| --- | --- | --- |
| 狀態與互動 | 維護 UI 分頁／模式／圖層／選中縣市／防抖計時器 | 完全無狀態（除記憶體唯讀模型單例與歷史 DataFrame 快取） |
| 參數驗證 | 前端非負數初檢（`runLivePredict()` 第 2116 行）與即時視覺紅字提示 | Pydantic 強型別與上下界檢查（`422`）＋ 22 縣市正規化與 ISO 日期檢查（`400`） |
| 業務計算 | 僅做顯示用之蒲福風級近似、雨量分級文字與法定比率即時預覽條 | 權威法定門檻計算（含日期覆寫）、四層預設補值、XGBoost/Logistic 推論與 TreeSHAP 計算 |
| 錯誤處理 | 統一透過 `fetchJson()` 檢查 `resp.ok` 後再解析 JSON；`runLivePredict()` 與 `loadTyphoonReplay()` 搭配 `AbortController` 取消過期請求並忽略 `AbortError`，真實錯誤顯示於 `#errBox` | 統一將業務 `ValueError` 轉換為 `HTTPException(400/404)` |

---

## 5. 品質審查實證與前端風險盤點

- **已通過之設計、安全與非同步強化**：
  - 靜態與即時頁面（`http://127.0.0.1:8088/`）均已通過 `impeccable detect` 審查：**0 項反模式（anti-patterns）、0 項警告（advisories）**。
  - **非同步競態防護**：`runLivePredict()` 與 `loadTyphoonReplay()` 均已配置獨立 `AbortController`（`state.predictController` / `state.replayController`），快速拖動滑桿或切換颱風時自動中止舊請求，避免回應亂序覆蓋畫面。
  - **統一 HTTP 錯誤檢查**：`init()` 與所有 API 呼叫皆透過 `fetchJson()` 先檢查 `resp.ok` 再解析 JSON，清楚回報 HTTP 狀態碼與後端 `detail`。
  - **DOM XSS 防禦縱深**：全面導入 `escapeHtml()` 工具函式，對所有寫入 `innerHTML` 之動態字串（縣市、首長姓名、政黨、來源標記、顯著符號等）進行 HTML 實體轉義。
- **仍待後續補強之前端項目（誠實標註）**：
  1. **自動化前端 E2E 測試**：`tests/` 目錄目前僅驗證 `GET /` 回傳 200、標題字串與安全標頭，⚠️ **目前尚未實作 Playwright / Cypress 等自動化瀏覽器 E2E 測試腳本**。
  2. **外部字體離線自託管**：Google Fonts 離線時會優雅降級至系統預設無襯線／等寬字體，⚠️ **目前尚未將 `Noto Sans TC` / `IBM Plex Mono` 納入本地 `/static/fonts/`**。
