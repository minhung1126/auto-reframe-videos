# 穩定性、使用者體驗與跨平台重構計劃

狀態：第一階段（PR 1–6）初始實作於 `v3.0.14`（`948e68e`～`ea9bbae`），並於 `v3.0.15`（`12f9936`）補齊可捲動確認／衝突對話框；經 `v3.0.15` 全面 Code Review（2026-12-02），**第二階段收斂計劃（第 9 節，PR 7–9 與後續清理修正）**已實作完成並合入 `main`（維持 `v3.0.15` 版號）。實機驗收仍依第 5、8 節列管為 `Pending`，舊設定遷移模組排定於 `v3.0.19` 移除。原第一階段提案檢查基準：`76538ab`（2026-11-09）。

建議保留 Python、FFmpeg、Tkinter 與現有處理核心，採逐步抽離的方式重構。
第一個交付重點是「可以安全停止、清楚知道處理結果、不同平台行為可驗證」，
接著改善介面與預覽。是否更換 GUI 框架留待原生驗收有明確證據後評估。

## 1. 現況與優先原因

現有基礎值得保留：`ffmpeg_execution.py` 已共用硬體回退與輸出生命週期；
`output_plans.py` 已有來源快照、碰撞檢查與輸出替換失敗回滾；
`gui_settings.py` 已把設定驗證移出 Tk；CI 已包含三平台測試及三種原生桌面建置。

以下「風險」來自程式碼檢查，未全部經過故障重現；不把原生待驗收項目視為已確認的產品缺陷。

| 優先度 | 現況與依據 | 重構要解決的問題 |
| --- | --- | --- |
| P0 | `gui.py` 共 2,129 行，同時負責 widgets、工作協調、設定、更新及事件分派；狀態由多個布林值管理 | 明確限制可執行操作，降低修改某一頁時影響整個工作流程的風險 |
| P0 | `run_parallel()` 內部建立 `FFmpegCancellation` 並掛在 `position_q`；GUI 無轉碼停止按鈕，工作中關閉視窗只提示等待 | 對外提供完整取消流程，涵蓋掃描、探測、轉碼、回退與輸出提交 |
| P0 | FFprobe／硬體探測使用有逾時的 `subprocess.run()`，但未加入轉碼的取消 registry；FFmpeg 讀取輸出沒有停滯偵測 | 取消時能收回所有受管子程序，長時間無回應時提供可理解的狀態 |
| P0 | `config_store.py` 使用固定 `config.json.tmp`；輸出使用固定 `<final>.tmp`，批次啟動會清理對應 tmp；現有 installer mutex 用於阻擋安裝，未阻擋第二個 app 實例 | 防止多實例互搶暫存檔或覆寫彼此設定；需以雙程序測試驗證 |
| P1 | GUI 的 event queue 無容量上限，`_drain_events()` 每次清空至 queue 為空；畫面日誌已有行數上限 | 大量影片／事件時維持 UI 回應，避免待消化事件無限制累積 |
| P1 | 批次結果是 `(success_count, failed_files)`；略過與真正轉碼成功未在彙總中分開；中斷會由 batch runner 回傳 `(0, [])` | 清楚區分成功、略過、失敗、取消與部分完成，保留已完成成果的資訊 |
| P1 | `ScrollableTab` 有 scrollbar，但沒有滑鼠滾輪／觸控板適配；多處採固定欄寬，原生 DPI 驗收仍待完成 | 改善 Windows 高 DPI、macOS 觸控板、中文字型、鍵盤與小螢幕使用體驗 |
| P1 | `desktop_smoke.py` 會建立 TkDND root 並測試軟體轉碼，但不完整操作 `AutoReframeGUI`；桌面文件的實機驗收矩陣仍為 Pending | 分開驗證核心、完整 GUI、安裝成品與真實 GPU；避免把能打包誤當作體驗已驗證 |
| P1 | 一般 CI test job 未固定 Python；desktop job 固定 Python 3.12，TkDND 要求 Tcl/Tk 8.x | 固定支援的執行組合，讓開發、測試與桌面版使用可比較的環境 |

## 2. 支援範圍與必須保留的行為

主要平台維持 Windows x64、macOS arm64、macOS x64；Linux 是核心與封裝驗證平台。
Windows 11 優先；Windows 10 22H2、macOS 13 的最低支援承諾須完成實機驗收。
Windows ARM64 原生版與 Linux 桌面分發不列入這次重構。

- 維持唯一入口 `python -m auto_reframe_core`、兩種模式與既有 Python API 使用方式。
- 保留上方文字／中央影片／下方文字、不可放大、偶數尺寸、旋轉資訊及浮水印公式等既有契約。
- 保留硬體優先 → 停用硬體解碼 → 軟體編碼的回退順序，以及多目標共用處理分支。
- 保留輸出命名、來源保護、確認後重新驗證、整組 tmp 成功後提交及失敗回滾。
- 設定與使用者資料路徑統一置於各平台使用者資料目錄；不保留舊版根目錄入口或 `workspace.json` 遷移。僅 `config.json`（含選用之舊文字檔與 PNG 浮水印參照）於 `v3.0.14`～`v3.0.18` 保留五個版本的驗證後自動遷移；`v3.0.19` 起停止相容並移除 `config_migration.py` 及呼叫點。
- 維持未簽署安裝檔與桌面手動更新政策；來源更新器的 URL、digest、manifest、解壓縮與回滾檢查保持完整。

## 3. 目標結構

以明確資料與少量服務物件分開責任，不引入大型框架或外掛系統。
新增模組初期維持在 `auto_reframe_core/` 同一層，符合現有 source Release 的 `*.py` allowlist。

```mermaid
flowchart TD
    UI[gui.py 與各頁面／對話框] --> Controller[JobController：狀態與操作]
    CLI[cli.py] --> Service[BatchService：準備／執行／結果]
    Controller --> Service
    Service --> Plan[output_plans：來源快照／輸出規劃與鎖定]
    Service --> Modes[reframe／compress：模式處理]
    Modes --> Exec[ffmpeg_execution：回退與提交]
    Exec --> Process[ProcessRunner：子程序／取消／進度]
    Service --> Probe[影片資訊與編碼器探測]
    Probe --> Process
    Process --> Platform[platform_profile／runtime_paths]
    Service -. 結構化事件 .-> Controller
    Controller -. 主執行緒呈現 .-> UI
```

具體邊界：

| 模組／概念 | 責任 |
| --- | --- |
| `job_models.py` | 不含 Tk 的 `JobRequest`、`TaskContext`、`JobEvent`、`VideoResult`、`BatchResult`；包含 job ID、來源身分、各目標結果與錯誤種類 |
| `job_controller.py` | 管理掃描、準備、確認、執行、取消、完成與關閉；更新操作以明確互斥規則協調 |
| `batch_runner.py` | 演進為 GUI／CLI 共用的服務，使用已固定的來源與設定快照，彙整結果 |
| `process_runner.py` | 啟動、登錄、逾時、終止、回收子程序；FFmpeg、FFprobe 與編碼器探測共用 |
| `gui.py`、`gui_*_view.py`、`gui_dialogs.py` | 啟動組裝、widgets、顯示與使用者操作；不直接執行轉碼或管理輸出交易 |
| `platform_profile.py`、`runtime_paths.py` | 平台辨識、worker 上限、原生開啟、程序旗標及資源／資料位置的既有分工 |
| `output_plans.py`、`output_locks.py` | 保留統一的輸出命名與路徑驗證，增加跨程序輸出所有權 |

把 `active_maps` 中依索引存取的 tuple 逐步改成具名、不可變資料物件；
先保留既有命令與輸出等價測試，再轉換內部表示。純幾何、文字與 graph 模組不依賴 GUI。
新內部 API 使用完整結果物件，既有 `VideoReframer.run()`／`VideoCompressor.run()`
由薄包裝保持既有回傳契約，避免把介面升級與內部拆分綁成一次大改。

## 4. 實作順序與驗收

### PR 1 — 固定基線與測試環境（P0，約 1–2 開發日）

- 固定一般 CI 的 Python 支援版本，記錄 Python／Tcl／Tk／TkDND／FFmpeg 與 OS／CPU。
- GUI job 明確要求 Tk 8.x 與可建立 TkDND root；環境缺漏應使該 job 失敗，不以整批 GUI skip 充當成功。
- 整理既有行為守衛與合成影片案例：中文字、旋轉、多目標、無音訊、浮水印、取消、回退及 promotion 回滾。
- 從第一天開始收集原生安裝／DPI／GPU 證據，不等所有程式完成後才找機器。

驗收：三平台核心測試及指定的 GUI 測試能明確區分通過、跳過與環境失敗；
既有受保護測試不被削弱。合成媒體留在暫存目錄，不使用個人影片。

### PR 2 — 工作狀態、結果與完整取消（P0，約 4–6 開發日）

- 先加入結果物件與 controller，再接 GUI「停止處理」及「停止後關閉」；不在 Tk 主執行緒等待 join 或終止程序。
- 由工作入口建立 `TaskContext`，明確傳遞取消狀態；移除依賴 queue 動態屬性的內部耦合。
- 取消涵蓋資料夾掃描、逐檔 preflight、FFprobe、編碼器探測、排隊任務、FFmpeg 與 promotion。
- 採用 `準備 → 等待確認 → 執行 → 取消中 → 結束` 的合法轉移；完成結果區分成功、部分失敗與取消。
- 子程序共用 terminate → 期限後 kill → wait/reap；取消後不開新重試、不提交未完成輸出。
- 將進度來源從解析人類可讀的 `time=` 日誌改為 FFmpeg `-progress` 的結構化輸出；分別持續讀取進度與 stderr，避免 pipe 堵塞。100% 轉碼後仍顯示「正在確認／提交輸出」，提交成功才顯示完成。
- 保留探測逾時；轉碼加入可觀察的停滯狀態與手動取消。硬性停滯門檻須由長片／慢碟測量決定，不能因慢速合法轉碼而誤殺。

驗收：在探測、轉碼、回退、提交邊界發出取消，所有受管程序都結束，tmp 正確清理，
已完成檔案保留；取消結果不顯示成成功或一般失敗。以本機合成案例為基準，
按鈕回饋目標小於 200 ms，受管程序取消目標 5 秒內完成；外接／網路磁碟異常另測並記錄。

### PR 3 — 多實例、設定與輸出可靠性（P0，約 3–5 開發日）

- 對實際輸出集合取得跨程序鎖，GUI 與 CLI 使用同一機制；採固定取得順序，衝突時指出被其他工作占用的目的地。第二階段（PR 7）進一步將 `.arv-output-<sha256>.lock` 移至 `user_data_root() / "locks/"`，不在輸出影片資料夾留下鎖檔。
- 鎖涵蓋 tmp 清理、轉碼與 promotion；只清理本工作有權管理的 tmp。採程序結束會釋放的鎖，避免只憑殘留檔名判斷工作仍在執行。第二階段（PR 7）並調整 preflight 寫入權限測試改對最近一個已存在上層目錄進行，延後至確認通過後才建立實際輸出子資料夾。
- 設定使用同目錄唯一暫存檔再 replace，並以鎖內版本／內容檢查處理多實例寫入衝突；僅換 tmp 名稱不足以避免設定互相覆蓋。
- 設定損壞時提供「查看問題、保留原檔後使用預設」復原入口，未知版本明確報錯；不靜默覆蓋。
- 將磁碟已滿、拒絕存取、Windows 檔案被占用、來源改變等轉成明確錯誤。只對可恢復的錯誤有限重試，保留原始診斷。
- 核對剩餘空間並說明估算限制，處理備份退回完整複製時的空間需求。

驗收：兩個獨立程序對同一輸出競爭、同時儲存設定、磁碟滿及中途替換失敗皆有測試；
無原始檔損壞、無跨工作 tmp 刪除、無靜默設定覆蓋。現有多檔回滾只保證程式可處理的失敗，
不宣稱突然斷電時整組檔案具備檔案系統交易原子性；重啟後殘留物必須可辨識且不可盲目刪除。

### PR 4 — 拆分 GUI 與改善事件處理（P1，約 3–4 開發日）

- 依檔案清單、模式設定、處理進度、更新對話框逐頁抽離；`gui.py` 保留啟動與組裝。
- 一次只改一個邊界，先保持外觀與操作結果，再調整互動。
- 所有事件帶 job ID；忽略過期工作事件，控制完成／錯誤／取消事件只套用一次。
- 每次 Tk drain 設定時間或筆數預算，合併同影片的高頻進度。完成／錯誤等事件不可丟失；佇列達限時不可讓取消流程死鎖。
- 用結構化 logger／事件取代工作期間全域 `redirect_stdout`／`redirect_stderr`；本機日誌輪替，診斷匯出避免夾帶影片、文字與完整個人路徑。

驗收：模擬 1,000 個工作與連續事件時，佇列／記憶體有上限，完成事件無遺漏；
參考機器的 UI 事件延遲 p95 目標低於 200 ms。測試從使用者操作與結果驗證，不依賴私有函式搬到哪個檔案。

### PR 5 — 原生平台互動一致性（P1，約 3–5 開發日）

- 平台分支集中使用 profile，既有 `runtime_paths` 保持路徑職責；補測大小寫、Unicode NFC/NFD、空白、單引號、長路徑、UNC 與外接磁碟。
- 保留保守的輸出碰撞拒絕策略，不對所有平台一律改寫檔名或轉小寫；不同檔案系統語意在原生環境驗證。
- 建立共用 Tk 樣式／字型／間距，欄寬可伸縮；測 Windows 100%、125%、150%、200% DPI 與跨螢幕移動。
- 加入焦點／游標所在區域的滑鼠滾輪與 macOS 觸控板捲動，避免全域綁定搶走文字編輯器事件。
- 補齊 Windows Ctrl、macOS Command 快捷鍵、Tab 焦點、Escape 關閉對話框與中文輸入法體驗。經確認：`Escape` 僅關閉對話框與預覽視窗，主視窗不綁定無確認直接中止轉碼的裸 `Escape`（停止工作統一按「停止處理」，避免中文輸入法選字或關閉下拉選單誤觸；第二階段 PR 8 修正）。
- TkDND 載入失敗時以可見訊息降級到「加入檔案／資料夾」，保留轉碼能力；正式成品 gate 仍要求 TkDND 成功，不用降級掩蓋打包問題。

驗收：Windows 與兩種 macOS 架構皆完成拖曳多檔、多資料夾、中文輸入、鍵盤操作、捲動及小螢幕測試；
Windows app 與安裝器各自有 DPI 證據。按鈕、文字、勾選框均可見且可操作。

### PR 6 — 操作回饋、預覽與失敗重試（P1／P2，約 3–5 開發日）

- 開始前呈現來源數、實際輸出尺寸、codec、目的地與既有檔案動作，欄位錯誤就地提示並保留輸入。
- 結果清楚區分轉碼完成、略過、失敗、取消；提供「開啟輸出位置」「查看原因」「只重試失敗項目」。
- 重試重新驗證來源與目的地，不盲目沿用過期 preflight；未經使用者確認不重跑取消項目。
- 提供非同步單幀預覽，可選時間點；共用正式 geometry／graph，展示裁切、上下文字與浮水印。快照工作可取消，連續變更設定時合併請求。
- 展示實際編碼器及回退原因。worker 預設先保留既有上限，再根據 GPU session、記憶體與 4K 批次測量決定保守的資源策略。
- 追加跨播放器測試，保留 H.265 `hvc1`、AAC 與 faststart；HDR／10-bit 先偵測並說明處理能力，色調映射或保留 HDR 作獨立功能決策。

驗收：預覽與正式輸出位置一致；失敗重試只執行選定項目；H.264 基準輸出在平台內建播放器可播放。
H.265 相容性依 OS／解碼器實測記錄，不承諾所有 Windows 環境均內建支援。
預覽屬 P2，可在 P0／P1 穩定性里程碑之後交付。

## 5. 跨平台驗收矩陣

既有建置流程繼續執行；新增的是完整 GUI 操作與原生證據，不是重建一套發布系統。

| 層級 | 平台／環境 | 必要案例 | 能證明的範圍 |
| --- | --- | --- | --- |
| 核心測試 | Linux、Windows、macOS；固定 Python | 幾何、設定、路徑、取消、回退、輸出鎖與回滾 | 邏輯與失敗分支 |
| GUI 整合 | Linux Xvfb + Tk 8.x；Windows／macOS 原生 Tk | 實際啟動 AutoReframeGUI、設定、檔案清單、開始／取消、錯誤復原 | 主執行緒邊界與完整操作流程 |
| Frozen 成品 | windows-x64、macos-arm64、macos-x64 | 清空 PATH、字型、TkDND、兩模式與兩 codec、中文路徑 | 隨附資源與打包完整性 |
| 實機安裝 | Win11；Win10 22H2 待證明；macOS arm64/x64，最低 OS 候選另測 | 兩種安裝範圍、首次啟動、升級、移動 app、解除安裝保留資料 | 原生安裝與資料生命週期 |
| 原生 UX | Windows 四種 DPI；macOS Retina／外接螢幕 | 拖曳、觸控板、中文輸入法、快捷鍵、縮放、焦點 | 使用者可見體驗 |
| 真實硬體／媒體 | 可取得的 NVENC／AMF／QSV／VideoToolbox | 硬體成功、故障回退、取消、多目標、長片、旋轉、VFR、無音訊 | GPU、解碼與播放器相容性 |

每份證據附版本、commit、OS、CPU、GPU、Python／Tk、縮放比例及結果。
合成媒體優先；未取得硬體的組合保持「待驗收」。目前不以 Linux 測試宣稱 DMG／Setup.exe 已通過。

## 6. 交付方式與估算

以一位熟悉專案的開發者估算，上述工作約 17–27 開發日，約 4–6 週；
原生設備取得、最低 OS 驗證及 GPU 問題排除時間另計。這是排程參考，不是完成承諾。

推薦第一個里程碑交付 PR 1–3：取消、結果可信與多實例資料保護。
第二個里程碑交付 PR 4–5：GUI 可維護性及跨平台互動。
第三個里程碑交付 PR 6：結果操作與預覽。原生驗收貫穿所有里程碑。

每個 PR 必須保持可執行、可測試、可回退；拆模組與改行為分開審查。
需要改 source Release allowlist、PyInstaller 收集或更新器的 PR，另跑封裝與 staging 驗證。
一般開發 PR 不混入版號調整或發布操作（僅在使用者明確指示發布時依規範執行）；未取得實機證據的原生平台與硬體項目維持 `Pending`，不以 CI smoke 宣稱已通過。

## 7. 第一階段提案前基線紀錄（`76538ab`，歷史快照）

以下數字與說明記錄 `76538ab` 提案當下（尚未動工修改應用程式前）之原始本機環境快照，與第 8 節實作後狀態刻意分開留存：

- 提案前已檢查 GUI、處理生命週期、輸出／設定儲存、平台路徑、編碼器、CI 與桌面驗收文件。
- 提案前在當時本機環境執行 `python -m unittest discover -s tests`：收集 169 項，159 項通過，10 項跳過，無失敗。
- 該 10 項為 `WatermarkGUISavingBehaviorTests`；測試前置檢查無法建立 TkDND root（當時環境缺少 `tkinterdnd2`、沒有 DISPLAY，且 Python 使用 Tcl/Tk 9.0，與產品要求的 8.x 不一致）。
- 提案前未安裝／更換環境依賴，未完成互動 GUI、Windows／macOS 安裝器、DPI 或 GPU 實機驗證；原提案 commit 僅新增計劃文件，未修改應用程式行為。


## 8. 第一階段實作與驗證對照（v3.0.14–v3.0.15）

第一階段依使用者指示額外納入自訂輸出子資料夾、設定自動移至 Application Support、五個版本相容期與發布操作，並於 `v3.0.15` 修正長摘要確認／衝突視窗版面；2026-12-02 經全面 Code Review 發現的收斂缺口另行歸入第 9 節追蹤。

| 階段 | 已實作項目 | 可重現驗證與證據（含待收斂備註） |
| --- | --- | --- |
| PR 1 | CI／Release／desktop 共用 Python 3.12；強制 Tk 8.x／TkDND／FFmpeg gate；記錄完整 runtime | `scripts.check_runtime --require-gui --require-ffmpeg`、CI runtime artifacts、原有行為守衛及合成媒體測試；缺 `tkinter` 環境匯入 GUI 模組不再 `SystemExit`（已於 PR 8／PR 9 收斂） |
| PR 2 | `job_models`、`JobController`、`TaskContext`、`BatchService`；停止及停止後關閉；掃描／探測／回退／轉碼／提交取消 | `test_job_services`、`test_cancellation`、`test_processing_lifecycle`、實際 GUI 停止按鈕測試 |
| PR 2 | `ProcessRunner` 共用 registry／terminate／kill／reap；FFmpeg stdout 使用 `-progress`，stderr 獨立排空；提交與停滯／恢復狀態 | 真實子程序取消／逾時、大量 stderr、結構化進度、停滯但不誤殺測試；停滯恢復事件與獨立除錯日誌已於 PR 7 修正 |
| PR 2 | 具名不可變 `OutputTarget`；每影片及每目標結果；`run_result()` 與舊 `run()` 薄包裝 | 真實轉碼後再略過、取消排隊任務保留既有成功、graph 及 API 守衛 |
| PR 3 | 實際輸出集合跨程序鎖，固定順序取得，涵蓋 tmp 清理到提交；OS 自動釋放 | 獨立子程序競爭、崩潰釋放、另一工作 tmp 不被刪除測試；鎖檔已移至 `user_data_root() / "locks/"` 且延後建子目錄（PR 7） |
| PR 3 | 唯一設定暫存檔／fsync／replace，鎖內 revision 比對，問題設定保留原檔後復原 | 兩個獨立程序同時儲存只有一個成功；損壞、未知版本、磁碟滿及復原測試；BOM／`OutputBusyError` 包裝已於 PR 7 補齊 |
| PR 3 | 明確錯誤種類、Windows sharing violation 有限重試、來源改變檢查、磁碟／備份容量估算 | 既有多檔回滾及失敗注入測試；取消中的備份可中止 |
| PR 3 | 輸出交易 journal；中斷殘留需先檢查，保留可復原備份 | `.arv-transaction-*.json`，不宣稱突然斷電時具有多檔原子性；跨子資料夾 journal 涵蓋範圍已於 PR 7 強化 |
| PR 4 | 拆成 files／modes／settings／activity／update／job／results／preview views，入口僅組裝 | 原有完整 GUI 設定、清單、主執行緒邊界測試保留；`last_result`／全失敗文案／預覽同步已於 PR 8 收斂 |
| PR 4 | job ID 過濾、完成事件只套用一次、128 筆／8 ms drain、進度合併、時序 `EventBuffer` | 1,000 工作及連續事件壓力測試，terminal 與結尾 `log` 無遺失；時序與非阻塞取消已於 PR 7 重構修正 |
| PR 4 | 不再全域 redirect stdout／stderr；結構化事件與輪替本機日誌；資料最少化診斷匯出 | `diagnostic_report` 不含完整路徑、檔名、文字或原始 stderr；`local_logger()` 鎖保護、`jobs.log` 遮罩與凍版 `application.log` 輪替已於 PR 9 補齊 |
| PR 5 | profile 集中平台決策、保守大小寫／Unicode 身分、共用樣式、可伸縮欄位、Windows DPI awareness | 既有跨平台路徑守衛；中文、空白、單引號合成案例；原生檔案系統及 DPI 待實機確認 |
| PR 5 | 區域滑鼠／觸控板捲動、Ctrl／Command 快捷鍵、Tab／Escape；TkDND 可見降級 | GUI 操作及正式成品 TkDND 強制 gate；`ScrollableTab` 滾輪邊界與移除主視窗裸 `Escape` 停工已於 PR 8 修正；IME／Retina／跨螢幕待實機確認 |
| PR 6 | 實際尺寸／codec／目的地／既有檔案動作／HDR 限制確認；錯誤就地保留輸入 | 既有確認與設定驗證測試；完整 GUI smoke |
| PR 6 | 結果動作、查看原因、選定失敗來源重試，重新 preflight，不自動重跑取消項目 | 失敗來源選取／新快照測試，已產生輸出數獨立保留 |
| PR 6 | 非同步可取消單幀預覽，選時間及目標，共用正式 graph，350 ms 合併設定變更 | 合成預覽尺寸與正式規劃一致，最新請求取消舊請求；目標選單同步與不產生空白 `*_text.txt` 已於 PR 8 修正 |
| PR 6 | 實際 encoder／回退原因；保留 worker 上限、hvc1／AAC／faststart，提示 HDR／10-bit | 真實 H.264／H.265 frozen smoke、既有 graph 守衛、faststart 及 8-bit 檢查 |
| 額外需求 | `output_subfolder` GUI／CLI／Python API 及持久化，套用兩種模式／兩種輸出位置 | 名稱／路徑拒絕、快照變更、中文 GUI 及來源保護測試 |
| 額外需求 | v3.0.14～v3.0.18 自動遷移；v3.0.19 起停用，屆時移除模組及呼叫點 | 五版本邊界、原檔刪除失敗回滾、新設定優先、文字／字型／選定 PNG 保留測試；唯讀舊目錄／CP950／PNG 回滾強化已於 PR 7 完成，v3.0.19 移除列管見第 9 節 |
| `ea9bbae` | macOS `hdiutil` 產生 `.dmg` 遇暫時性 `Resource busy` 時有限重試（最多 4 次） | `tests/test_desktop_build.py` 重試／失敗案例測試 |
| v3.0.15（`12f9936`） | `_ScrollableDialog` 限制確認與輸出衝突視窗尺寸並將操作按鈕固定於捲動區外 | `tests/test_gui_confirmation.py` 長路徑、800×600 小螢幕、放大字級、預設按鈕與取消測試 |

第一階段實作當下於開發機（Linux x86_64、Python 3.13.5、Tcl/Tk 8.6.16、TkDND 2.9.4、FFmpeg 7.1.5）執行了當時的 207 項單元／整合測試、完整 GUI 及清空 PATH 的 frozen smoke；`v3.0.15` 發布後測試庫共含 211 項 `test_*` 方法，第二階段收斂與後續清理完成後測試庫共含 253 項 `test_*` 方法（本機無 `tkinter`／FFmpeg 的精簡檢查環境仍須透過含 Tk 8.x 與 FFmpeg 的 CI／測試環境取得完整證據）。

Windows 11／10 22H2 實機安裝、兩種安裝範圍、升級／解除安裝保留資料、Windows app 與 installer 的四種 DPI、macOS 兩架構與最低 OS、IME／觸控板／外接螢幕、UNC／長路徑／外接碟及真實 GPU／VFR／長片／系統播放器矩陣仍須實機證據。在取得相應設備驗證前，維持 [DESKTOP_DISTRIBUTION.md](DESKTOP_DISTRIBUTION.md) 的 `Pending` 狀態。

## 9. 第二階段收斂計劃（v3.0.15 Code Review 改善項目與 v3.0.19 退場排程）

2026-12-02 對 `v3.0.15`（`12f9936`）進行逐檔程式碼審查，發現更新器錯誤回報、事件佇列保序、檔案系統去重、設定遷移復原、GUI／預覽同步與 CI／封裝防禦細節等缺口。以下 PR 7–9 及合併後之清理／Windows 封裝相容性修正（維持 `v3.0.15` 版號、不主動觸發 release）均已實作完成並交由三平台 CI 與桌面建置驗證；實機硬體驗收仍依 [DESKTOP_DISTRIBUTION.md](DESKTOP_DISTRIBUTION.md) 列管，舊設定遷移模組排定於 `v3.0.19` 移除：

### PR 7 — 核心事件佇列、檔案系統、輸出鎖與更新器關鍵修復（P0）

- **更新失敗紀錄與安裝器安全強化**（`updater.py`、`update_installer.py`、`gui.py`、`gui_update_view.py`）：
  - `launch_installer()` 將實際 `error_log_path`（預設 `logs_root(create=False) / "update-error.log"`，測試可隨 `data_root` 隔離）寫入 `install-plan.json`；`update_installer.py` 統一寫入與清理該指定路徑（寫入前先建立父目錄），不再寫入 `install_root` 或在 `finally` 被 `_cleanup_work_dir()` 立即刪除的 `args.plan.parent`；`AutoReframeGUI.__init__` 在傳入自訂 `data_root` 時不讀取或刪除真實使用者的 `UPDATE_ERROR_PATH`。
  - Windows `_process_running()` 為 `OpenProcess`、`WaitForSingleObject` 與 `CloseHandle` 明確宣告 `argtypes`／`restype`（避免 64 位元 `HANDLE` 被截斷為 32 位元 `c_int`），並將 `OpenProcess` 因 `ERROR_ACCESS_DENIED`（5）失敗視為程序仍在執行。
  - `apply_update()` 改以 `_path_key()`（NFC + casefold）配對新舊 managed files，避免 Windows／macOS 大小寫或 Unicode 正規化改名誤報 `Unmanaged update path already exists` 或在寫入後刪掉新檔；`_copy_into_place()` 先檢查並移除既有 `.update-tmp` symlink，並以 `replace_with_retry()` 處理 Windows 暫時性鎖檔。
  - `stage_update()` 補齊 `entry.orig_filename == entry.filename`、路徑正規字串檢核（拒絕 `//` 與尾端 `/`）、壓縮法白名單（`ZIP_STORED`／`ZIP_DEFLATED`）與實際寫出位元組數核對；`prepare_update()` 在下載前先檢查本機 `.release-manifest.json` 與 `find_local_modifications()`。
- **`EventBuffer` 保序、進度合併與非阻塞取消**（`job_controller.py`、`gui_update_view.py`）：
  - 重構 `EventBuffer` 為保留事件先後時序的結構：同影片高頻 `progress`／`stalled` 與 `update_progress`（修正 `tuple`／`str` 取 `.index` 產生 bound method 導致 `update_progress` 無法合併的錯誤）原地合併並保持時序位置，確保 `log` 不會被優先排空的 `control`（`done`／`error`／`preflight_error`／`cancelled`）超車後遭 `accepts()` 丟棄。
  - 調整超過千筆影片時的大量排隊／生命週期事件處理，避免 `self.control.put()` 阻塞背景執行緒與取消流程；`_finish_update_staged()` 補呼叫 `_complete_controller()` 防止滯留進度覆寫結束狀態。
- **檔案系統與設定遷移／復原邊界**（`video_list.py`、`config_store.py`、`config_migration.py`、`gui_settings.py`、`gui.py`）：
  - `collect_videos()` 僅在 `stat.st_ino != 0` 且 `stat.st_dev != 0` 時啟用 `(st_dev, st_ino)` 去重，修正 exFAT／SMB／FUSE 等 `st_ino == 0` 掛載只保留第 1 支影片、其餘靜默略過的問題。
  - `load_config()` 改用 `utf-8-sig` 相容外部編輯器寫入的 UTF-8 BOM；`migrate_config()` 與 `ConfigSession.recover()` 統一捕捉 `(OSError, OutputBusyError)` 轉為 `ConfigStoreError` 且使用 `replace_with_retry()`；舊 `*_text.txt` 讀取失敗時比照 `reframe.py` 回退系統編碼；遷移回滾時清理本次新建的 `watermark/*.png`；`targets` 覆寫採 per-mode 合併保留未指定模式預設；舊設定遷移失敗（包含系統級唯讀舊安裝目錄無法建 `.lock` 或刪檔）時於 GUI 啟動提供可恢復路徑（保留舊檔不動並以預設啟動／開啟查看／取消），不直接阻斷程式啟動或彈出重複錯誤對話框。
- **輸出鎖移轉、延後建立輸出目錄與轉碼細節**（`output_locks.py`、`output_plans.py`、`ffmpeg_execution.py`、`process_runner.py`、`compress.py`、`reframe.py`）：
  - 跨程序 `.arv-output-<sha256>.lock` 移至 `user_data_root() / "locks/"`，維持本機各輸出路徑互斥同時避免在影片輸出資料夾留下隱藏或可見 `.lock` 檔。
  - `_check_output_writes()` 改對最近一個已存在的上層目錄測試寫入權限，延後至使用者按下確認後才建立輸出目標子資料夾，取消 preflight 不留下空資料夾。
  - `.arv-transaction-*.json` 寫入與檢查涵蓋整批共用輸出根目錄（解決跨子資料夾多目標漏檢問題）；`prepare_video_batch()` 補透過 `tool_path("ffprobe", config.ffprobe_path)` 解析路徑；區分 `ProcessRunner` 停滯與恢復通知；`compress.main()` 結尾對齊 `pause_for_windows_shell()` 避免非互動管線拋出 `EOFError`；`ffmpeg_debug_*.log` 確保 `logs_root()` 存在並區分來源／重試次數或改為附加，保留硬體失敗的原始診斷。

驗收：新增 `run_plan()` 失敗回報端對端測試、`st_ino == 0` 多檔選取測試、千部影片佇列與結尾 `log` 不遺失測試、唯讀／BOM／CP950 遷移與 PNG 回滾測試、跨子資料夾 journal 測試，並驗證取消 preflight 不殘留空輸出目錄且輸出資料夾無 `.lock` 檔。

### PR 8 — GUI 穩定性、快捷鍵調整、預覽同步與無 Tk 測試隔離（P0／P1）

- **無 `tkinter` 匯入隔離與測試資料保護**（`gui.py`、`gui_*_view.py`、`gui_style.py`、`gui_dialogs.py`、`tests/test_*.py`）：
  - 將缺少 `tkinter` 的 `SystemExit` 檢查移至實際建立 GUI root／呼叫 `gui.main()` 時，並讓核心守衛測試直接由 `gui_constants`／`gui_settings` 等無 Tk 模組匯入純邏輯，使無 `tkinter` 環境可完整執行非 GUI 核心測試（僅顯式需要真實 Tk 的測試略過，`check_runtime --require-gui` 仍強制失敗）。
  - `WatermarkGUISavingBehaviorTests` 隔離 `legacy_config_paths()` 與 `UPDATE_ERROR_PATH`，防止測試期間意外遷移並刪除開發者工作目錄根節點的 `config.json`。
- **事件迴圈韌性與 `<Escape>` 行為修正**（`gui_job_view.py`、`gui_style.py`、`gui_files_view.py`）：
  - `_drain_events()` 將 `self.root.after(20, self._drain_events)` 納入 `finally`（檢查 `winfo_exists()`），防止單一事件處理例外永久終止 GUI 背景事件迴圈。
  - **移除 `app.root` 裸 `<Escape>` 呼叫 `stop_job()` 的全域綁定**：`Escape` 僅關閉對話框與預覽視窗，取消批次任務統一透過「停止處理」按鈕，避免中文輸入法組字取消或關閉下拉選單時無確認中止轉碼。
  - 處理／掃描／更新期間阻止 `_add_videos`／`_add_folder`（含 `Ctrl+O`／`Cmd+O`）開啟選檔對話框；確認對話框返回後重新檢查 `JobState.CANCELLING`。
- **設定路徑、結果列與狀態同步**（`gui_settings_view.py`、`gui_job_view.py`、`gui_update_view.py`、`gui_modes_view.py`、`gui_results_view.py`）：
  - 統一於 `_collect_settings`、`_create_variables`、`_apply_settings_to_widgets` 與 `_validate_batch_resources` 對 `font_path` 執行 `.expanduser()`，並使相對字型路徑對齊 `self.resource_dir`（修正由 Finder／捷徑啟動時依 `Path.cwd()` 解析寫壞 `config.json`）。
  - 延後至確認開始執行後才覆蓋 `last_result` 與隱藏 `result_actions`；區分 `ResultStatus.FAILED`（「失敗」）與 `ResultStatus.PARTIAL`（「部分失敗」）；單次衝突對話框選擇不再回寫全域 `skip_existing_var`；批次結束／取消後同步恢復 `check_update_button`／`install_update_button` 狀態，修正 `save_settings_for_upgrade` 記憶體同步與「影片工作區」過時用語；儲存／還原成功清除 `field_error_var`、清理驗證 `trace_add`、補齊浮水印與輸出資料夾欄位聚焦、`_add_target` 改依 `self.settings["final_ratio"]` 整數交叉相乘檢查，並為診斷匯出補上 `OSError` 提示。
- **預覽視窗同步與 `ScrollableTab` 滾輪修復**（`gui_preview_view.py`、`preview.py`、`gui_style.py`、`platform_profile.py`）：
  - 切換模式或增刪／重設輸出目標時同步更新預覽視窗「輸出目標序號」下拉值並校正超界序號；切換模式、編輯目標、切換選取影片與插入 `©` 時更新預覽，移除未加入目標之 `ratio_var` 的多餘觸發；`render_preview()` 在 API 預設值下不再於磁碟寫出空白 `*_text.txt`，並加上 `-v error` 與友善無畫面訊息；停止／關閉預覽時取消 `preview_after` 並釋放 `preview_image`。
  - 修復 `ScrollableTab._wheel` 面對內部 Tk 字串路徑 subwidget 的 `AttributeError`、短內容頁面（`yview() == (0.0, 1.0)`）的跳動問題，以及關閉單一分頁時誤清同視窗其他分頁滾輪綁定的缺陷；`open_directory()` 背景等待回收 `Popen` 子程序。

驗收：無 `tkinter` 環境跑完整 `unittest` 零 `ImportError`／`SystemExit`；GUI 測試涵蓋主視窗 `Escape` 不誤停工作、重試取消保留結果列、預覽跨模式與多目標同步、相對字型儲存及 `ScrollableTab` 滾輪邊界。

### PR 9 — 日誌輪替／隱私、CI 媒體測試保證與封裝衛生（P1）

- **日誌輪替、隱私與 `runtime_report` 修正**（`diagnostics.py`、`job_models.py`、`cli.py`、`runtime_report.py`）：
  - `local_logger()` 補上初始化執行緒鎖、支援測試環境 `data_root` 隔離與多實例安全寫入，並遮罩寫入 `jobs.log` 的本機檔案路徑；凍版 `application.log` 改為單一具上限輪替日誌且延後至 `--desktop-smoke` 分支之後開啟，smoke 成功後刪除 `.threads.log`。
  - `runtime_report()` 在非凍版且缺 `tkinterdnd2` 時回報 `"unavailable"`（不誤報 `"bundled"`），且 `require_gui=False` 時安全捕捉 `ConfigStoreError`／`OSError`／`JSONDecodeError`。
- **CI 媒體測試、Windows Vendor 快取與封裝檢查強化**（`.github/workflows/*.yml`、`scripts/*.py`、`packaging/*`）：
  - `ci.yml` 與 `release.yml` 三平台 `test` job 明確安裝並檢查 `ffmpeg`／`ffprobe`，確保合成媒體測試實際執行而非靜默 skip。
  - 將 Windows MinGW runtime DLL、GCC 版本與授權收集前移至 `build_ffmpeg_vendor.py`（納入 `build/vendor` 快取產物，消除跨週期快取與滾動更新 MSYS2 的 ABI／授權漂移），並在 `requirements-build.txt` 固定 `pefile`。
  - `packaging/windows.iss` 與 `platform_profile.py` 補齊跨工作階段 `Global\AutoReframeVideosDesktop` mutex 與繁體中文語言檔（仍須搭配 Windows 100%／125%／150%／200% 原生實機截圖驗收）。
  - `scripts/build_release.py` 將 `"fonts/*"` 收斂為明確檔案清單 `("fonts/NotoSerifTC.ttf", "fonts/LICENSE")` 並與 `verify_release.py` 共同強制檢查根目錄 `LICENSE`；強化 `build_desktop.py`／`verify_desktop.py`／`verify_frozen_local.py`／`prepare_desktop_vendor.py` 的暫存目錄清理、完整授權清單核對與壓縮檔防禦檢查。

驗收：三平台 CI `runtime.json` 明確記錄可用 FFmpeg 且整合測試實際執行；來源 Release staging 與桌面封裝單元測試全部通過。

### 排程維護門檻 — `v3.0.19` 移除舊設定遷移模組

- 依「僅保留 `v3.0.14`～`v3.0.18` 五個版本」契約，於版號升至 `v3.0.19` 時移除 `auto_reframe_core/config_migration.py`、`runtime_paths.legacy_config_paths()`、`gui_settings.py` 與 `gui.py` 之遷移呼叫點，並清理對應遷移測試與文件說明。
