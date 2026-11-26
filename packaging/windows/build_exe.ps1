param(
    [switch]$WithAI,
    [switch]$WithDesktop
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
Set-Location $ProjectRoot

Write-Host "==> 準備 Windows 打包環境..." -ForegroundColor Cyan

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "未偵測到 uv，改用標準 python venv..." -ForegroundColor Yellow
    if (-not (Test-Path ".venv-build")) {
        python -m venv .venv-build
    }
    $PyExe = Resolve-Path ".venv-build\Scripts\python.exe"
    & $PyExe -m pip install --upgrade pip
    $Extras = @()
    if ($WithAI) { $Extras += "ai" }
    if ($WithDesktop) { $Extras += "desktop" }
    $Spec = if ($Extras.Count -gt 0) { ".[{0}]" -f ($Extras -join ",") } else { "." }
    & $PyExe -m pip install $Spec pyinstaller
} else {
    if (-not (Test-Path ".venv-build")) {
        uv venv .venv-build
    }
    $PyExe = Resolve-Path ".venv-build\Scripts\python.exe"
    $Extras = @()
    if ($WithAI) { $Extras += "ai" }
    if ($WithDesktop) { $Extras += "desktop" }
    $Spec = if ($Extras.Count -gt 0) { ".[{0}]" -f ($Extras -join ",") } else { "." }
    uv pip install --python $PyExe $Spec pyinstaller
}

Write-Host "==> 執行 PyInstaller 打包單一執行檔 SubAlign.exe..." -ForegroundColor Cyan
& $PyExe -m PyInstaller packaging\windows\subalign.spec --clean --noconfirm

Write-Host ""
Write-Host "✅ 打包完成！執行檔位於：" -ForegroundColor Green
Write-Host "   $ProjectRoot\dist\SubAlign.exe" -ForegroundColor White
Write-Host "   提示：可直接雙擊啟動，或將影片與字幕拖曳到 SubAlign.exe 圖示上開啟。" -ForegroundColor Gray
