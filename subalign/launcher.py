from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from subalign.app import SUB_EXTS, VIDEO_EXTS, create_app


def _find_free_port(host: str = "127.0.0.1", preferred: int = 8765) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 8765


def _find_app_browser() -> str | None:
    if sys.platform.startswith("win"):
        candidates = [
            shutil.which("msedge"),
            shutil.which("chrome"),
            shutil.which("chromium"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        ]
    else:
        candidates = [
            shutil.which("google-chrome-stable"),
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            shutil.which("chromium-browser"),
            shutil.which("brave"),
            shutil.which("microsoft-edge-stable"),
            shutil.which("vivaldi-stable"),
        ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _wait_ready(url: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/capabilities", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.1)
    return False


def _open_window(url: str, force_browser: bool = False) -> tuple[subprocess.Popen[bytes] | None, Path | None]:
    if not force_browser:
        try:
            import webview  # type: ignore

            webview.create_window("SubAlign 影韻字幕校準", url, width=1360, height=880, min_size=(960, 640))
            webview.start()
            return None, None
        except ImportError:
            pass
        except Exception:
            pass

    app_browser = _find_app_browser()
    if app_browser:
        profile_dir = Path(tempfile.mkdtemp(prefix="subalign_app_"))
        try:
            proc = subprocess.Popen(
                [
                    app_browser,
                    f"--app={url}",
                    f"--user-data-dir={profile_dir}",
                    "--window-size=1360,880",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return proc, profile_dir
        except Exception:
            shutil.rmtree(profile_dir, ignore_errors=True)

    webbrowser.open(url)
    return None, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="subalign",
        description="SubAlign 影韻字幕校準 — 跨平台電影中文字幕時間軸工具 (Windows / Arch Linux)",
    )
    parser.add_argument("files", nargs="*", help="可選：直接開啟的影片與字幕檔案路徑")
    parser.add_argument("--port", type=int, default=8765, help="本機伺服器連接埠 (預設自動挑選)")
    parser.add_argument("--no-open", action="store_true", help="僅啟動伺服器，不自動開啟視窗")
    parser.add_argument("--browser", action="store_true", help="強制使用瀏覽器視窗而非 pywebview")
    args = parser.parse_args(argv)

    initial_video: str | None = None
    initial_sub: str | None = None
    for f in args.files:
        p = Path(f)
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS and initial_video is None:
            initial_video = str(p)
        elif ext in SUB_EXTS and initial_sub is None:
            initial_sub = str(p)

    host = "127.0.0.1"
    port = _find_free_port(host, args.port)
    url = f"http://{host}:{port}"
    app = create_app(initial_video=initial_video, initial_subtitle=initial_sub)

    log_cfg = None if sys.stdout is None else uvicorn.config.LOGGING_CONFIG
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", log_config=log_cfg)
    server = uvicorn.Server(config)

    if args.no_open:
        print(f"SubAlign Studio running at {url}")
        server.run()
        return 0

    # Check if pywebview is going to run blocking on the main thread
    use_pywebview = False
    if not args.browser:
        try:
            import webview  # type: ignore  # noqa: F401

            use_pywebview = True
        except ImportError:
            use_pywebview = False

    if use_pywebview:
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()
        _wait_ready(url)
        _open_window(url, force_browser=False)
        server.should_exit = True
        srv_thread.join(timeout=2.0)
        return 0

    def opener() -> None:
        if _wait_ready(url):
            started = time.monotonic()
            proc, profile_dir = _open_window(url, force_browser=True)
            if proc is not None:
                proc.wait()
                elapsed = time.monotonic() - started
                if profile_dir:
                    shutil.rmtree(profile_dir, ignore_errors=True)
                # If the dedicated app window ran for >2s and was closed by the user, shut down server cleanly
                if elapsed > 2.0:
                    server.should_exit = True

    threading.Thread(target=opener, daemon=True).start()
    if sys.stdout is not None:
        print(f"SubAlign Studio 啟動中：{url}")
        print("按 Ctrl+C 或關閉應用程式視窗即可結束程式。")
    server.run()
    return 0
