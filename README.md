# SubAlign 影韻字幕校準

跨平台（**Windows** / **Arch Linux**）電影中文字幕時間軸精準同步工具，針對各字幕站下載常見的固定偏移、FPS 速度漂移、剪輯版本斷點與亂碼編碼問題設計，結合極速免模型引擎、可選本地 Whisper AI 與視覺化波形多錨點鎖定，確保 100% 對齊。

## 核心能力

- **混合全能對齊引擎**：
  1. **音訊語音偵測（預設免模型極速）**：內建 `PyAV` + 語音頻段能量/諧波/調變 VAD，忽略低頻爆炸與穩態背景配樂，支援多幀率（`23.976 ↔ 24 ↔ 25`）線性擬合與片中剪輯斷點分段偵測。
  2. **內嵌 / 參考字幕比對**：直接從 MKV / MP4 擷取內嵌原文字幕軌（如英文軌）或載入外掛參考字幕，進行跨語系時間結構與雙語關鍵詞精準對齊。
  3. **Whisper AI 語音對齊（可選）**：安裝 `faster-whisper` 後支援「極速 AI 錨點採樣（約 20 秒）」與「全片 AI 掃描」，在大量配樂或國語/雙語影片上進一步提升命中率。
- **百分百互動校準工作區**：
  - **即時片段試聽 & 畫面預覽**：自動即時轉碼 MKV / HEVC / AC3 / DTS 片段（15ms 純音訊或 fMP4 畫面同步），即時顯示字幕疊加效果。
  - **互動波形時間軸**：可在波形上直接拖曳字幕方塊（支援全域平移、此行起往後平移、單行微調）。
  - **多錨點鎖定**：1 點固定平移、2 點線性解算 FPS 漂移、3 點以上分段精準內插。
- **中文編碼與特效無損支援**：
  - 自動辨識 `UTF-8`、`UTF-8-BOM`、`Big5 (CP950)`、`GB18030/GBK`、`UTF-16`。
  - 完整支援 `.srt`、`.ass`、`.ssa`、`.vtt`，並於倍速校正時等比例縮放 ASS 內嵌 `\fad` / `\t` / `\move` / `\k` 標籤時間。

---

## 安裝與使用方式

### 1. Arch Linux

#### 方式 A：使用 `uv` 一鍵安裝（推薦，符合 PEP 668）
```bash
chmod +x packaging/arch/install-arch.sh
./packaging/arch/install-arch.sh

# 若需同時安裝可選的 Whisper AI 語音對齊或原生視窗：
./packaging/arch/install-arch.sh --with-ai --with-desktop
```
安裝後可直接執行 `subalign`，或從桌面選單開啟「SubAlign 影韻字幕校準」。

#### 方式 B：使用 `PKGBUILD` 建置 Arch 套件
```bash
# 將專案打包為 tarball 後使用 makepkg 安裝
mkdir -p /tmp/subalign-pkg
git archive --format=tar.gz --prefix=subalign-0.1.0/ -o /tmp/subalign-pkg/subalign-0.1.0.tar.gz HEAD
cp packaging/arch/PKGBUILD /tmp/subalign-pkg/
cd /tmp/subalign-pkg && makepkg -si
```

---

### 2. Windows 10 / 11

#### 方式 A：使用 `uv` 直接啟動（免打包）
先安裝 [uv](https://docs.astral.sh/uv/) 後，雙擊 `packaging\windows\launch.bat`，或在終端執行：
```powershell
uv run subalign
```

#### 方式 B：打包獨立 `SubAlign.exe`
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_exe.ps1

# 若需一併內建 Whisper AI 與原生桌面視窗：
powershell -ExecutionPolicy Bypass -File packaging\windows\build_exe.ps1 -WithAI -WithDesktop
```
完成後即可使用 `dist\SubAlign\SubAlign.exe`（也支援直接將影片或字幕檔拖放到 `.exe` 圖示開啟）。

---

## 開發測試

```bash
uv run pytest
```
