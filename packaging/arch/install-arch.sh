#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

WITH_AI=0
WITH_DESKTOP=0

for arg in "$@"; do
  case "$arg" in
    --with-ai) WITH_AI=1 ;;
    --with-desktop) WITH_DESKTOP=1 ;;
    *)
      echo "未知參數: $arg (可用: --with-ai, --with-desktop)"
      exit 1
      ;;
  esac
done

EXTRAS=""
if [[ "$WITH_AI" -eq 1 && "$WITH_DESKTOP" -eq 1 ]]; then
  EXTRAS="[ai,desktop]"
elif [[ "$WITH_AI" -eq 1 ]]; then
  EXTRAS="[ai]"
elif [[ "$WITH_DESKTOP" -eq 1 ]]; then
  EXTRAS="[desktop]"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "未偵測到 uv，嘗試透過 pacman 或官方腳本安裝 uv..."
  if command -v pacman >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo pacman -S --needed --noconfirm uv
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

echo "==> 安裝 SubAlign${EXTRAS} 到獨立工具環境 (遵循 Arch PEP 668)..."
uv tool install --force --editable "${PROJECT_ROOT}${EXTRAS}"

APP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
mkdir -p "$APP_DIR" "$ICON_DIR"

cp "$SCRIPT_DIR/subalign.svg" "$ICON_DIR/subalign.svg"
sed "s|^Exec=.*|Exec=$HOME/.local/bin/subalign %F|" "$SCRIPT_DIR/subalign.desktop" > "$APP_DIR/subalign.desktop"

echo ""
echo "✅ 安裝完成！"
echo "   執行指令: subalign"
echo "   或直接從桌面環境選單開啟「SubAlign 影韻字幕校準」。"
