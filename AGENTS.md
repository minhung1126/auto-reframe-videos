# AGENTS.md — AI 開發與維護規範

## 專案定位

`auto-reframe-videos` 是以 Python、FFmpeg／FFprobe 與 Tkinter 建立的跨平台影片工具，
提供：

- 將來源影片裁切後置入固定畫布的 Reframe 模式；
- 保留來源比例、只縮小與轉碼的 Compress 模式；
- Windows／macOS 共用 GUI；
- H.264／H.265 硬體編碼偵測與軟體回退；
- 多目標單次解碼、平行批次、PNG 浮水印；
- 經驗證的 GitHub Release 建置與安全自動更新。

Windows 與 macOS 是主要使用平台；日常開發與測試改為在本機環境執行，驗證匯入、
核心邏輯、Tk／TkDND GUI、FFmpeg 整合、Release 建置與 Linux frozen smoke。
原始碼版使用外部 FFmpeg／FFprobe；桌面版隨附 Python、Tcl/Tk、FFmpeg／FFprobe 與字型。
桌面版只提供 OS／CPU 對應安裝檔的手動升級；自動更新列入第二階段。

## 修改原則

1. 先查看 `git status` 與相關 diff。工作樹可能包含使用者尚未提交的變更；不得覆寫、
   還原、暫存或順手提交不屬於目前任務的檔案。
2. 以現行程式碼與測試中的行為契約為準。測試失敗時修正實作，不得為了變綠而削弱
   守衛測試。
3. 使用者入口統一為 `python -m auto_reframe_core`；不得重新加入根目錄 Python
   相容入口或分模式啟動器。
4. 所有實作放入 `auto_reframe_core/`；根目錄只保留跨平台啟動器、必要設定、
   文件、授權與專案目錄。
5. 不得將個人媒體、浮水印、帳號資料、Email、Notebook metadata、憑證或本機路徑
   加入版本控制或 Release。

## 不可破壞的 Reframe 版面

Reframe 輸出由上而下永遠是三層：

1. `top_text.txt`／GUI 上方文字：位於上方黑色補邊。
2. 裁切、縮放後的來源影片：置中位於畫面中央。
3. `bottom_text.txt`／GUI 下方文字：位於下方黑色補邊。

不得顛倒、合併、移除或重新解讀三個區域。

上方文字：

- 水平置中；
- 由影片上緣向上增長；
- 最下面一行靠近影片上緣，距離由 `text_margin` 控制。

下方文字：

- 水平置中；
- 由影片下緣向下增長；
- 第一行靠近影片下緣，距離由 `text_margin` 控制。

受保護實作與測試：

```text
auto_reframe_core/reframe_geometry.py
auto_reframe_core/text_layout.py
auto_reframe_core/ffmpeg_graphs.py
tests/test_behavior_guards.py
```

## Drawtext 與文字處理契約

- 文字以 UTF-8／UTF-8-SIG 為主要格式；讀取後移除 `\r`，只移除尾端多餘的
  newline，不能破壞中間空白行。
- GUI 直接提供的文字與文字檔必須經過相同正規化。
- 多行文字必須先在 Python 使用 `.splitlines()`，每行產生獨立的 `drawtext`
  filter；傳給單一 `text=` 的內容絕不可含 newline。
- 反斜線、單引號與冒號必須由 `escape_drawtext_text()` 處理。
- 每個文字 filter 必須含 `expansion=none`，讓 `%` 保持字面值；不得重新以 `%%`
  取代這項契約。
- 每個文字 filter 必須含 `fix_bounds=true`。
- 上方文字 Y 座標必須使用 FFmpeg 完整變數名稱 `ascent`，不得簡寫成 `a`。
- 文字尺寸、間距與邊距以 1920px 高為基準依輸出高度縮放。

## 目標、尺寸與輸出識別

Python API 統一使用 `targets`：

```python
# ReframeConfig
{"ratio": (4, 5), "resolution": "source", "vcodec": h265}

# CompressConfig
{"resolution": "1080p", "vcodec": h264}
```

GUI 設定檔則使用版本化文件，且把兩種模式分開：

```json
{
  "version": 1,
  "settings": {
    "targets": {
      "reframe": [],
      "compress": []
    },
    "watermarks": {
      "reframe": {},
      "compress": {}
    }
  }
}
```

支援解析度：

- `4k`
- `2k`
- `1080p`／`fhd`
- `720p`／`hd`
- `480p`
- `360p`
- `source`

支援 codec：`h264`、`h265`。

尺寸契約：

- `resolution` 是「不大於指定值的最大標準解析度」，永遠不可插值放大來源。
- 編碼輸出寬高必須是有效偶數；需要對齊時向下取偶數，不能向上放大。
- Reframe target 的中央影片比例不得比 `final_ratio` 更窄高，避免失真與負補邊。
- `get_video_info()` 的 `width`／`height` 是 FFmpeg autorotate 後的顯示尺寸；
  `source_width`／`source_height` 與 `coded_width`／`coded_height` 保留原始資訊。
- 旋轉資訊優先採用 display matrix，再回退至 legacy `rotate` tag；接近 90° 倍數
  的角度依 FFmpeg 的 ±0.5° 行為處理。修改時必須通過 `tests/test_video_info.py`。
- 多個 target 若解析成完全相同的路徑與有效輸出，可去重；若同一路徑代表不同尺寸
  或輸出身分，必須明確報錯，不得靜默覆寫。
- 輸出命名與 `.tmp`／final 規劃集中在 `auto_reframe_core/output_plans.py`。

## PNG 浮水印契約

- GUI 只掃描目前使用者資料目錄小寫 `watermark/` 內的 `.png`／`.PNG`，排序後顯示。
- 使用者浮水印屬本機資料，不得加入 Git 或 Release。
- 啟用浮水印時必須有可讀檔案；位置（支援 3×3 錨點九宮格選擇圈圈）、寬度比例、透明度（預設 80% / 0.8，opacity < 1.0 時以 `colorchannelmixer=aa={opacity}` 處理）與邊距都要驗證。
- 浮水印在每個輸出解析度完成縮放與文字處理後套用，再依 codec 分支，避免重複工作。
- 單張 PNG 必須以 `eof_action=repeat:shortest=0:repeatlast=1` 覆蓋完整影片。
- 浮水印等比例與垂直插入延續 Lightroom 幾何模型：裁切重製預設 `watermark_width_ratio=0.15`（Lightroom 15），影片壓縮預設 `watermark_width_ratio=0.10`（Lightroom 10），垂直插入預設 `watermark_margin=3`。
- 若輸出畫布為 `Wo × Ho`、PNG 完整畫布為 `Wm × Hm`，縮放倍率固定使用
  `s = ratio × sqrt((Wo × Ho) / (Wm × Hm))`；輸出 PNG 寬高分別為
  `Wm × s`、`Hm × s`，FFmpeg 以 `iw`／`ih` 與 `-2` 保持原始比例。
- `watermark_margin=3` 表示 Lightroom 垂直插入值 3。下方 PNG 畫布邊距固定使用
  `round(0.03 × sqrt(Wo × Ho))`；PNG 自帶透明留白屬畫布的一部分，必須自然縮放，
  不得裁掉或另加補償。
- 目前幾何驗證用的本機 PNG 畫布為 1008×96；alpha 內容範圍為
  `(16, 16)–(992, 80)`。該尺寸只用來驗證公式，PNG 本身與檔名不得加入 Git、
  測試 fixture 或 Release。
- 有浮水印的輸出路徑與檔名必須含 `_wm`，不可與無浮水印輸出共用身分。

相關位置：

```text
auto_reframe_core/watermark.py
auto_reframe_core/ffmpeg_graphs.py
auto_reframe_core/output_plans.py
auto_reframe_core/gui_options.py
```

## FFmpeg、硬體回退與取消

- 平台判斷與 worker 上限只放在 `auto_reframe_core/platform_profile.py`。
- 編碼器探測與 encoder-specific args 只放在
  `auto_reframe_core/encoder_profiles.py`。
- Filter graph 與 FFmpeg command 組裝集中在
  `auto_reframe_core/ffmpeg_graphs.py`。
- 同解析度的多 codec 輸出應共用解碼、縮放、文字與浮水印分支。
- 硬體失敗的順序必須保持：
  1. 硬體優先；
  2. 若使用硬體解碼，停用硬體解碼但保留硬體編碼；
  3. 若使用硬體編碼，最後回退至軟體解碼與 `libx264`／`libx265`。
- VideoToolbox 不可被當成 decode-side `-hwaccel` 值。
- 缺少 FFmpeg、探測逾時與子程序錯誤必須是可捕捉、可回退或可向使用者說明的失敗。
- `KeyboardInterrupt`／批次取消狀態必須傳播到所有 worker，終止已註冊的 FFmpeg
  子程序，逾時後才 kill，並阻止新的重試或輸出 promotion。
- 未完成輸出只寫入 `.tmp`；整組成功後才 promotion。取消或失敗要清理本次 `.tmp`，
  已完成的 final 輸出則保留。

取消與子程序生命週期由 `auto_reframe_core/process_runner.py`（`ProcessRunner`、
`ProcessCancellation`、`TaskCancelled`）、`auto_reframe_core/job_controller.py`、
`auto_reframe_core/job_models.py`（`TaskContext`）、`auto_reframe_core/video_utils.py`
相容介面（`FFmpegCancellation`、`run_ffmpeg_with_progress()`、`run_parallel()`）、
`tests/test_cancellation.py` 與 `tests/test_job_services.py` 共同守衛。

## GUI 與設定檔契約

- 統一入口為 `python -m auto_reframe_core`；省略 mode 時啟動 GUI，也支援
  `reframe` 與 `compress` mode。
- Windows／macOS 雙擊啟動器分別為 `run.bat` 與 `run.command`，兩者都只啟動
  統一入口的 GUI mode。
- 不保留舊版入口或工作區遷移。依本次使用者指示，只有 config.json 保留五個版本的自動遷移：v3.0.14～v3.0.18；v3.0.19 起停止相容並移除 `config_migration.py` 及呼叫點。新檔驗證成功後才刪舊檔，既有新設定不可被舊檔覆寫。
- GUI 使用共用待處理影片清單，支援多選、資料夾掃描與 Windows/macOS 拖曳；直接處理
  原始檔，不複製或搬移，不建立固定 `input/`、`output/`，不讀寫 `workspace.json`。
- 設定與浮水印放在 `runtime_paths.user_data_root()`：Windows
  `%LOCALAPPDATA%\Auto Reframe Videos`；macOS
  `~/Library/Application Support/Auto Reframe Videos`。設定為 `config.json`，浮水印為 `watermark/`。
- Windows logs 位於使用者資料目錄 `logs/`；macOS logs 位於
  `~/Library/Logs/Auto Reframe Videos/`。系統級安裝的每位使用者資料皆獨立。
- `config.json.example` 是完整預設來源；關於頁開啟實際設定檔，不存在時先原子建立完整預設。
  外部修改下次啟動載入，提醒先關閉程式。GUI 上下方文字只由 GUI 編輯並保存在設定檔。
- 輸出預設為各影片來源目錄的 `auto-reframe/`，也支援共用指定資料夾；處理開始前固定清單、
  檢查所有實際輸出、寫入權限、跨來源碰撞與原始檔保護。不得靜默覆寫碰撞。
- GUI／CLI／Python API 支援選填 `output_subfolder`，只能是單一有效資料夾名稱。輸出規劃快照、鎖及碰撞檢查必須包含該名稱。
- 所有工作由 `JobController`／`TaskContext` 持有 job ID、取消與輸出所有權；內部不可再把取消物件動態掛到 queue。`PositionQueue` 僅供既有 callback API 相容。
- 輸出鎖必須跨程序、按固定順序取得，涵蓋 tmp 清理到提交；`.arv-output-<sha256>.lock` 置於 `user_data_root() / "locks/"`，且 preflight 寫入權限檢查對最近一個已存在上層目錄進行，不在確認前提前建立輸出目標子資料夾。設定使用 `ConfigSession` 做內容版本檢查及唯一暫存檔原子寫入。
- GUI 背景工作不得全域 redirect stdout/stderr；事件以 job ID 過濾、進度合併、每次 drain 有預算。取消不可等候事件佇列；Tk 主執行緒不可 join 或回收子程序。`Escape` 僅用於關閉對話框與預覽視窗，主視窗不得綁定無確認直接中止轉碼的裸 `Escape`（第二階段 PR 8 修正）。
- CLI 保留 `--input-dir`、`--output-dir` 與選填 `--output-subfolder`。所有來源／輸出規劃維持既有命名與取消、tmp 清理、promotion 契約。
- 設定檔寫入必須維持版本驗證、UTF-8 與 temporary-file replace 的原子流程。
- Tk widget 只能在主執行緒更新；背景處理、更新檢查與下載結果透過 queue／`after()`
  回到主執行緒。
- 影片處理中不得同時安裝更新；更新前必須儲存並驗證目前設定。

## 安全更新與 Release 契約

版本唯一來源：

```text
auto_reframe_core/version.py
```

更新器必須維持：

- 只接受 `minhung1126/auto-reframe-videos` 的 latest stable Release；
- 嚴格驗證 canonical Release／asset URL、唯一資產名稱、大小與 GitHub SHA-256 digest；
- 限制 API、ZIP、解壓縮總量、檔案數與壓縮比；
- 拒絕 traversal、絕對路徑、Windows reserved names、symlink、重複或 Unicode／
  大小寫碰撞路徑；
- 驗證 `.release-manifest.json` 的版本、逐檔尺寸、mode 與 SHA-256；
- 保護 `.git`、`.update-backups`、`config.json`、`input/`、`output/`、
  `top_text.txt`、`bottom_text.txt`、`watermark/`；
- 拒絕在 Git working tree 或 frozen 桌面版中自動安裝原始碼，也不得覆寫使用者修改過的 managed files；
- 先備份、交易式取代，失敗時回滾，最後才重新啟動；
- 只清理由 updater 建立且位於系統暫存目錄的
  `auto-reframe-update-*` 工作目錄。

Release 建置必須維持：

- `scripts/build_release.py` 的明確 allowlist；不得改為「打包整個 repository」；
- Release 不含測試、workflows、Agent 指示、個人浮水印、輸入輸出、設定或秘密；
- Release 版本只能從 `auto_reframe_core.version.__version__` 取得，不得在 workflow
  手動輸入；tag 必須與該版本完全一致；
- ZIP 內含逐檔 manifest、固定檔案模式與可重現時間戳；
- 根目錄 `LICENSE`、`THIRD_PARTY_NOTICES.md`、`fonts/LICENSE` 與官方字型一併保留；
- `scripts/verify_release.py` 必須透過與 GUI 相同的 staging 路徑驗證成品；
- `.github/workflows/release.yml` 只能由指向 default branch commit 的 `vX.Y.Z` tag
  push 觸發，先驗證 tag 與程式版本一致，再通過 Windows、macOS、Linux 測試，
  最後以最小 `contents: write` 權限發布。

使用者明確要求「發布／執行 release」時，即視為要求執行完整發布流程（單純建置 Release 工具或編輯發布文件不觸發發布）：先依使用者指定提升
`VERSION`；未指定版本層級時預設提升 patch 版號。完成必要驗證後，只提交並推送
本次發布範圍的變更到 default branch，再建立並推送完全相符的 `vX.Y.Z` tag，
由 tag push 自動觸發 Release workflow；不得要求使用者到 Actions 手動輸入版本。
發布前並須依 `docs/PUBLIC_RELEASE_CHECKLIST.md` 完成隱私、Release immutability 與
repository hardening 檢查。

## 隱私、授權與第三方檔案

- `.gitignore` 中的 runtime、Notebook、秘密檔案與簽署材料規則不得弱化。
- 不得提交 Gmail、Colab metadata、Drive 路徑、個人 watermark／社群識別、
  `.env`、credentials、private keys、輸入影片或輸出影片。
- 修改歷史、刪除 refs、reflog 或執行 aggressive GC 都是不可逆操作，只有使用者
  明確授權時才能進行。
- 專案程式碼是 **All Rights Reserved**；不得自行改成開放原始碼授權或移除
  `LICENSE`。
- `fonts/NotoSerifTC.ttf` 是 Google Fonts 官方檔，固定來源 commit、SHA-256、
  Adobe copyright 與 SIL OFL 1.1 記錄在 `THIRD_PARTY_NOTICES.md` 與
  `fonts/LICENSE`。更換字型時必須同時更新來源、雜湊、notice、license 與測試。

## 專案結構與職責

```text
run.bat                         Windows GUI 啟動器
run.command                     macOS GUI 啟動器
config.json.example             GUI 已提交預設值
auto_reframe_core/
  __init__.py                   套件標記
  __main__.py                   `python -m auto_reframe_core` 統一入口
  cli.py                        GUI／Reframe／Compress mode 路由
  reframe.py                    ReframeConfig、處理器與工作協調
  compress.py                   CompressConfig、處理器與工作協調
  batch_runner.py               BatchService、快照驗證與批次總結
  job_models.py                 JobRequest、TaskContext、JobEvent 與結果模型
  job_controller.py             工作狀態機與有界 EventBuffer
  job_errors.py                 錯誤分類與 Windows sharing retry
  process_runner.py             受管子程序登錄、取消、-progress 與 pipe 排空
  ffmpeg_execution.py           硬體回退重試與輸出生命週期
  ffmpeg_graphs.py              Reframe／Compress filter graph
  encoder_profiles.py           硬體編碼探測與 encoder args
  output_plans.py               尺寸、命名、去重、交易與 tmp/final 計畫
  output_locks.py               OS 檔案鎖與路徑正規化身分
  reframe_geometry.py           裁切、置中、補邊與 final canvas
  text_layout.py                受保護的 top/video/bottom 排版
  watermark.py                  浮水印驗證與 overlay helpers
  target_specs.py               targets 驗證與正規化
  video_list.py                 原始影片清單、資料夾掃描與去重
  video_utils.py                FFprobe、bitrate、進度、平行化與相容介面
  preview.py                    非同步可取消單幀預覽服務
  config_store.py               版本化 GUI 設定讀寫與 ConfigSession
  config_migration.py           v3.0.14～v3.0.18 舊設定自動遷移（v3.0.19 移除）
  runtime_paths.py              唯讀資源與使用者設定、watermark、logs 路徑
  runtime_report.py             GUI／Tk／TkDND／FFmpeg 執行環境報告
  diagnostics.py                輪替本機日誌與資料最少化診斷匯出
  platform_profile.py           平台差異、worker 上限、DPI 與 mutex
  gui.py                        GUI 啟動組裝與設定復原協調
  gui_constants.py              GUI 常數、標籤與路徑定義
  gui_options.py                GUI label/key、比例解析、PNG 掃描
  gui_style.py                  共用 Tk 樣式、DPI 幾何、捲動與快捷鍵
  gui_settings.py               Tk 無關設定驗證與有效設定載入
  gui_dialogs.py                可捲動確認／衝突對話框與日誌格式化
  gui_files_view.py             待處理影片清單與輸出位置頁籤
  gui_modes_view.py             Reframe／Compress／進階設定頁籤
  gui_settings_view.py          GUI 設定收集、套用與欄位錯誤提示
  gui_activity_view.py          處理進度表格與事件日誌頁籤
  gui_job_view.py               工作控制、事件排空與視窗關閉流程
  gui_results_view.py           結果操作列、錯誤詳情與重試失敗項目
  gui_preview_view.py           單幀預覽視窗與防抖排程
  gui_update_view.py            關於／更新頁籤與更新互動流程
  gui_smoke.py                  完整 GUI 流程自動化自我測試
  desktop_smoke.py              成品 Tk／軟體轉碼自我測試
  updater.py                    Release 查詢、下載、驗證與 staging
  update_installer.py           交易式安裝、備份、回滾、重啟
  version.py                    VERSION／__version__
packaging/
  desktop.spec                  PyInstaller 明確資源清單與 windowed 入口
  windows.iss                   目前／所有使用者安裝、使用中升級阻擋、保留使用者資料
  ffmpeg-sources.json            FFmpeg 與靜態依賴確切來源 commit／SHA-256
  runtime-licenses.json          Python／Tcl／Tk 授權文字固定來源與雜湊
  requirements-build.txt         桌面建置固定依賴
  licenses/tkdnd.txt             隨附 TkDND 授權文字
scripts/
  build_desktop.py               原生三架構建置、授權與 FFmpeg 功能檢查
  build_ffmpeg_vendor.py         三平台固定原始碼建置 FFmpeg、硬體 headers、授權與來源紀錄
  prepare_desktop_vendor.py      雜湊固定與安全解壓 FFmpeg bundle
  desktop_icons.py               桌面安裝圖示產生工具
  verify_desktop.py              資源、隱私、最低 OS、清空 PATH 的成品測試
  verify_desktop_set.py          三份未簽署安裝檔的版本、commit、checksum gate
  verify_frozen_local.py         Linux 實際打包及清空 PATH 的 Tk／轉碼驗證（非分發成品）
  build_release.py               Release allowlist、manifest、ZIP、checksum
  verify_release.py              用 updater staging 驗證 Release
  check_runtime.py               執行環境驗證 CLI（--require-gui／--require-ffmpeg）
tests/
  test_entrypoint.py             統一入口、模式路由與 Windows UTF-8
  test_behavior_guards.py        版面、graph、targets、GUI、浮水印守衛
  test_cancellation.py           中斷與 FFmpeg 子程序終止
  test_job_services.py           行程管理、跨程序鎖、設定遷移與控制器測試
  test_processing_lifecycle.py   批次準備、輸出交易、備份回滾與生命週期測試
  test_progress_reporting.py     進度事件、預估與 GUI 歷史格式測試
  test_gui_background.py         GUI 背景掃描／執行／取消與無鎖定行為測試
  test_gui_confirmation.py       可捲動確認／衝突對話框與長摘要測試
  test_gui_settings.py           GUI 設定驗證與持久化測試
  test_preview_workflows.py      單幀預覽與結果操作流程測試
  test_video_selection.py        多檔／資料夾掃描、去重與確認資訊測試
  test_watermark_settings.py     浮水印設定驗證與儲存測試
  test_runtime_paths.py          資源／使用者資料與日誌路徑測試
  test_release_builder.py        Release allowlist、manifest、字型來源
  test_updater.py                下載、解壓、安裝、回滾安全性
  test_desktop_build.py          桌面打包、hdiutil 重試與 vendor 驗證測試
  test_desktop_updates.py        桌面手動更新路徑與目標選擇測試
  test_video_info.py             FFprobe rotation／display dimensions
  input_smoke.py                 真實影片短片 smoke test
```

新增共用功能時先放到對應模組，不要重新把平台判斷、輸出命名、graph、文字排版、
浮水印或更新安全邏輯散回入口檔案。

## 完成前驗證

所有開發與程式修改一律優先在本機環境執行完整驗證（不再依賴遠端 CI 作為日常測試
流程；跨平台原生安裝檔與 Release 發布仍依對應契約辦理）。

所有程式修改至少執行（無頭 Linux 環境使用 `xvfb-run -a`；已有原生桌面顯示或
Windows／macOS 環境時可省略 `xvfb-run -a`）：

```bash
python -m compileall -q auto_reframe_core tests scripts
python -m auto_reframe_core --help
xvfb-run -a python -m scripts.check_runtime --require-gui --require-ffmpeg
xvfb-run -a python -m unittest discover -s tests
git diff --check
```

本機測試環境需求與注意事項：

- 本機測試環境須具備 Python 3.12（含 Tcl/Tk 8.x 的 `tkinter`）、`requirements.txt`
  （`tkinterdnd2`）、含 `drawtext`／`libx264`／`libx265` 的 `ffmpeg`／`ffprobe`，
  以及無頭 Linux 環境用的 `xvfb-run`（`Xvfb` 與 `xauth`）。
- 若本機將測試工具鏈與 wrapper 安裝於使用者目錄（如 `$HOME/.local/bin`），在非互動
  shell 執行前應先將 `$HOME/.local/bin` 置於 `PATH` 前端，確保使用具備完整依賴的
  `python`、`ffmpeg`、`ffprobe` 與 `xvfb-run`。
- 完整本機測試須實際執行所有 Tk／TkDND GUI 與 FFmpeg 媒體整合測試，不得以缺
  `tkinter`、缺 `DISPLAY` 或缺 `ffmpeg` 略過整合測試作為常態；僅其他作業系統專屬
  項目（如非目前平台的檔案系統限制）可依條件略過。
- 若本機尚未齊備上述測試依賴，應先補足本機環境後再執行完整測試。
- 修改 Release／updater／version 時另在本機執行：

```bash
python scripts/build_release.py
python -m scripts.verify_release
```

- 修改打包設定（`packaging/`）、資源載入、GUI／TkDND 或啟動流程時，另需具備
  `packaging/requirements-build.txt` 並在本機執行（驗證後清理產生的 `build/`）：

```bash
xvfb-run -a python -m scripts.verify_frozen_local
```

- 修改真實 FFmpeg 版面或 graph 時，在取得使用者允許且有非敏感測試影片後執行：

```bash
python tests/input_smoke.py path/to/video.mp4 --seconds 2
```

完成後再次確認：

- `git status` 只包含本次任務預期檔案；
- 沒有 staged 使用者變更；
- 沒有新增 runtime data、個人識別或秘密；
- 若有跨平台原生（Windows／macOS 實機硬體、DPI、安裝檔）或本機無法執行的項目，
  清楚說明原因與尚未驗證的風險。


## 桌面安裝成品契約

- 以 `docs/DESKTOP_DISTRIBUTION.md` 為建置與實機驗收規範。
- 三個 native target：macos-arm64、macos-x64、windows-x64；不得在 Linux 宣稱已驗證 DMG／Setup.exe。
- 預設由各 native runner 依 `packaging/ffmpeg-sources.json` 固定來源 commit／SHA-256 建置 FFmpeg。
  替代 vendor bundle 必須固定 HTTPS URL 與 SHA-256，包含精確 source offer、build recipe、完整 licenses。
- 不得使用 `--enable-nonfree`；libx264/libx265 的 GPL 再分發要求必須核對。
- 使用者已明確決定永遠不做開發者簽署，僅供自行使用。所有桌面建置與 CI 固定產生未簽署安裝檔，
  不要求 Apple Developer ID、Windows 憑證、notarization 或 stapling；不得重新加入簽署流程。
  保留版本、commit、checksum、資源與轉碼驗證。macOS arm64 工具鏈必要的 ad-hoc 結構標記不使用憑證。
- macOS 13.0 是目前建置上限候選值，必須核對所有 Mach-O load commands 並在實機驗收後才宣稱最低支援版本。
- Windows 11 優先，Windows 10 22H2 必須實機驗證；Windows ARM64 不列入首版原生支援。
- 沒有 reviewed vendor 或測試硬體時必須如實列出未完成驗收，不能用本機 Linux 或 CI smoke 取代硬體／安裝體驗。

## 安裝範圍與拖曳驗收

- Windows 安裝器提供僅目前使用者（`%LOCALAPPDATA%\Programs\Auto Reframe Videos`）與
  所有使用者（`%ProgramFiles%\Auto Reframe Videos`）模式；只有安裝器的系統級安裝要求管理員權限。
  程式日常執行使用一般使用者，升級／解除安裝保留使用者資料。
- macOS 維持 DMG 拖曳安裝：`~/Applications/Auto Reframe Videos.app` 或
  `/Applications/Auto Reframe Videos.app`；不增加自訂精靈。
- TkDND 依賴固定版本，打包相應 OS／CPU 的原生元件、Python wrapper 與完整授權；
  frozen smoke 必須載入 TkDND 並註冊 drop target。TkDND 2.9.3／2.9.4 要求 Tcl/Tk 8.x。
- Windows 安裝器桌面捷徑與完成頁必須以 100%、125%、150%、200% 原生畫面驗收，
  包括中文字型、控制項尺寸、列高、間距及 DPI；設定變更或 Linux GUI 不足以宣稱修復完成。
- Windows/macOS 原生驗收包含兩種安裝範圍、首次啟動、拖曳、多來源輸出、設定檔及 watermark 資料夾開啟。
  無法執行時明確列為待驗收，維持未簽署政策。
