from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
import mimetypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Literal
import uuid

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from subalign.aligner import (
    AlignmentResult,
    FPS_PRESETS,
    align_document_to_reference_subtitle,
    align_document_to_signal,
)
from subalign.media import (
    MediaInfo,
    analyze_media_audio,
    extract_audio_window,
    extract_embedded_subtitle,
    probe_media,
    render_preview_mp4,
    render_preview_wav,
)
from subalign.subtitles import (
    AnchorPoint,
    SubtitleDocument,
    SyncSegment,
    analyze_hygiene,
    apply_affine,
    apply_anchors,
    apply_segments,
    export_subtitle_bytes,
    fix_overlaps,
    parse_subtitle_bytes,
    parse_subtitle_file,
    reset_to_original,
)
from subalign.vad import AudioAnalysis, analyze_audio_array
from subalign.whisper_engine import get_whisper_status, run_whisper_alignment


def _resolve_static_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "subalign" / "static"
        if candidate.exists():
            return candidate
    return Path(__file__).parent / "static"


STATIC_DIR = _resolve_static_dir()
VIDEO_EXTS = {".mkv", ".mp4", ".avi", ".mov", ".wmv", ".ts", ".m2ts", ".flv", ".webm", ".rmvb", ".m4v"}
SUB_EXTS = {".srt", ".ass", ".ssa", ".vtt"}


class PathPayload(BaseModel):
    path: str


class EmbeddedSubPayload(BaseModel):
    sub_index: int = 0
    role: Literal["target", "reference"] = "reference"


class AlignStartPayload(BaseModel):
    engine: Literal["audio_vad", "reference", "whisper"] = "audio_vad"
    audio_index: int = 0
    ref_sub_index: int | None = None
    detect_fps: bool = True
    detect_cuts: bool = True
    whisper_model: str = "tiny"
    whisper_scan: Literal["quick", "full"] = "quick"
    whisper_lang: str = "auto"


class NudgePayload(BaseModel):
    delta_ms: int
    start_cue_idx: int = 0
    end_cue_idx: int | None = None


class CueEditPayload(BaseModel):
    index: int
    start_ms: int
    end_ms: int
    scope: Literal["single", "from_here", "all"] = "single"
    text: str | None = None


class AffinePayload(BaseModel):
    scale: float
    offset_ms: float = 0.0
    from_original: bool = False


class SegmentEditItem(BaseModel):
    start_cue_idx: int
    end_cue_idx: int
    scale: float
    offset_ms: float
    label: str = ""


class SegmentsEditPayload(BaseModel):
    segments: list[SegmentEditItem]


class AnchorItem(BaseModel):
    orig_ms: int
    target_ms: int
    cue_index: int | None = None
    label: str = ""


class AnchorsPayload(BaseModel):
    anchors: list[AnchorItem]
    mode: Literal["linear_fit", "piecewise"] = "linear_fit"


class FixOverlapsPayload(BaseModel):
    min_gap_ms: int = 40
    min_duration_ms: int = 200


class ExportPayload(BaseModel):
    target_format: Literal["original", "srt", "ass", "vtt"] = "original"
    encoding: str = "utf-8"
    preserve_tags: bool = True
    save_path: str | None = None
    create_backup: bool = True


class DialogPickPayload(BaseModel):
    kind: Literal["video", "subtitle", "save"] = "video"
    initial_dir: str | None = None
    suggested_name: str | None = None


def _snapshot_doc(doc: SubtitleDocument, anchors: list[AnchorPoint]) -> dict[str, Any]:
    return {
        "cues": [(c.start_ms, c.end_ms, c.raw_payload, c.text) for c in doc.cues],
        "anchors": [AnchorPoint(a.orig_ms, a.target_ms, a.cue_index, a.label) for a in anchors],
    }


def _restore_snapshot(doc: SubtitleDocument, snap: dict[str, Any]) -> list[AnchorPoint]:
    for cue, (s, e, raw_p, txt) in zip(doc.cues, snap["cues"]):
        cue.start_ms = s
        cue.end_ms = e
        cue.raw_payload = raw_p
        cue.text = txt
    return [AnchorPoint(a.orig_ms, a.target_ms, a.cue_index, a.label) for a in snap["anchors"]]


class StudioState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="subalign_"))

        self.video_path: Path | None = None
        self.video_is_temp: bool = False
        self.media_info: MediaInfo | None = None
        self.audio_cache: dict[int, AudioAnalysis] = {}

        self.subtitle_path: Path | None = None
        self.doc: SubtitleDocument | None = None
        self.ref_doc: SubtitleDocument | None = None

        self.anchors: list[AnchorPoint] = []
        self.anchor_mode: Literal["linear_fit", "piecewise"] = "linear_fit"
        self.last_alignment: AlignmentResult | None = None

        self.undo_stack: list[dict[str, Any]] = []
        self.redo_stack: list[dict[str, Any]] = []

        self.job: dict[str, Any] = {
            "id": None,
            "running": False,
            "progress": 0.0,
            "message": "",
            "error": None,
            "result": None,
        }

    def push_undo(self) -> None:
        if self.doc is None:
            return
        self.undo_stack.append(_snapshot_doc(self.doc, self.anchors))
        if len(self.undo_stack) > 60:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def clear_temp_video(self) -> None:
        if self.video_is_temp and self.video_path and self.video_path.exists():
            try:
                self.video_path.unlink()
            except OSError:
                pass
        self.video_is_temp = False

    def cleanup(self) -> None:
        self.clear_temp_video()
        try:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except OSError:
            pass
        self.executor.shutdown(wait=False)


def _serialize_doc_state(state: StudioState) -> dict[str, Any]:
    doc = state.doc
    if doc is None:
        return {"loaded": False}

    hygiene = analyze_hygiene(doc)
    suggested_save_path = ""
    stem = Path(state.video_path).stem if state.video_path else Path(doc.source_name or "subtitle").stem
    ext = f".{doc.format}" if doc.format in ("srt", "ass", "ssa", "vtt") else ".srt"
    parent_dir = (
        state.video_path.parent
        if state.video_path
        else (state.subtitle_path.parent if state.subtitle_path else Path.home())
    )
    suggested_save_path = str(parent_dir / f"{stem}.synced{ext}")

    return {
        "loaded": True,
        "source_name": doc.source_name,
        "subtitle_path": str(state.subtitle_path) if state.subtitle_path else None,
        "suggested_save_path": suggested_save_path,
        "format": doc.format,
        "encoding": doc.encoding,
        "cue_count": len(doc.cues),
        "dialogue_count": sum(1 for c in doc.cues if c.is_dialogue),
        "duration_ms": doc.duration_ms(),
        "hygiene": hygiene,
        "can_undo": len(state.undo_stack) > 0,
        "can_redo": len(state.redo_stack) > 0,
        "anchors": [asdict(a) for a in state.anchors],
        "anchor_mode": state.anchor_mode,
        "alignment": asdict(state.last_alignment) if state.last_alignment else None,
        "reference": {
            "loaded": state.ref_doc is not None,
            "source_name": state.ref_doc.source_name if state.ref_doc else None,
            "cue_count": len(state.ref_doc.cues) if state.ref_doc else 0,
        },
        "cues": [
            {
                "index": c.index,
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "orig_start_ms": c.orig_start_ms,
                "orig_end_ms": c.orig_end_ms,
                "delta_ms": c.start_ms - c.orig_start_ms,
                "text": c.text,
                "style": c.style,
                "is_dialogue": c.is_dialogue,
            }
            for c in doc.cues
        ],
    }


def _find_sibling_subtitles(video_path: Path) -> list[dict[str, str]]:
    folder = video_path.parent
    if not folder.exists():
        return []
    v_stem = video_path.stem.lower()
    items: list[tuple[int, Path]] = []
    try:
        for p in folder.iterdir():
            if p.is_file() and p.suffix.lower() in SUB_EXTS:
                score = 0 if p.stem.lower().startswith(v_stem[: min(12, len(v_stem))]) else 1
                items.append((score, p))
    except OSError:
        return []
    items.sort(key=lambda t: (t[0], t[1].name.lower()))
    return [{"name": p.name, "path": str(p)} for _, p in items[:15]]


def _run_native_file_dialog(kind: str, initial_dir: str | None, suggested_name: str | None) -> tuple[bool, str | None]:
    init = initial_dir if (initial_dir and Path(initial_dir).exists()) else str(Path.home())

    if sys.platform.startswith("win"):
        # Prefer tkinter on Windows (bundled with python.org & PyInstaller)
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            if kind == "video":
                path = filedialog.askopenfilename(
                    initialdir=init,
                    title="選擇電影 / 影片檔案",
                    filetypes=[("影片檔案", "*.mkv *.mp4 *.avi *.mov *.wmv *.ts *.m2ts *.webm *.flv"), ("所有檔案", "*.*")],
                )
            elif kind == "subtitle":
                path = filedialog.askopenfilename(
                    initialdir=init,
                    title="選擇中文字幕檔案",
                    filetypes=[("字幕檔案", "*.srt *.ass *.ssa *.vtt"), ("所有檔案", "*.*")],
                )
            else:
                path = filedialog.asksaveasfilename(
                    initialdir=init,
                    initialfile=suggested_name or "synced.srt",
                    title="儲存校正後字幕",
                    filetypes=[("字幕檔案", "*.srt *.ass *.vtt"), ("所有檔案", "*.*")],
                )
            root.destroy()
            return True, (path or None)
        except Exception:
            return False, None

    # Linux (Arch / KDE / GNOME / Hyprland)
    zenity = shutil.which("zenity")
    if zenity:
        cmd = [zenity, "--file-selection", f"--filename={init.rstrip('/')}/"]
        if kind == "save":
            cmd.extend(["--save", "--confirm-overwrite", f"--filename={Path(init) / (suggested_name or 'synced.srt')}"])
            cmd.append("--title=儲存校正後字幕")
        elif kind == "video":
            cmd.extend(["--title=選擇影片檔案", "--file-filter=影片檔案 | *.mkv *.mp4 *.avi *.mov *.ts *.webm *.wmv *.m4v", "--file-filter=所有檔案 | *"])
        else:
            cmd.extend(["--title=選擇字幕檔案", "--file-filter=字幕檔案 | *.srt *.ass *.ssa *.vtt", "--file-filter=所有檔案 | *"])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode == 0:
                return True, proc.stdout.strip() or None
            if proc.returncode in (1, 5):  # cancelled
                return True, None
        except Exception:
            pass

    kdialog = shutil.which("kdialog")
    if kdialog:
        if kind == "save":
            cmd = [kdialog, "--getsavefilename", str(Path(init) / (suggested_name or "synced.srt")), "*.srt *.ass *.vtt"]
        elif kind == "video":
            cmd = [kdialog, "--getopenfilename", init, "*.mkv *.mp4 *.avi *.mov *.ts *.webm|影片檔案"]
        else:
            cmd = [kdialog, "--getopenfilename", init, "*.srt *.ass *.ssa *.vtt|字幕檔案"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode == 0:
                return True, proc.stdout.strip() or None
            if proc.returncode == 1:
                return True, None
        except Exception:
            pass

    # Fallback to tkinter if tk is installed on Arch (`pacman -S tk`)
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        if kind == "video":
            path = filedialog.askopenfilename(initialdir=init, title="選擇影片檔案")
        elif kind == "subtitle":
            path = filedialog.askopenfilename(initialdir=init, title="選擇字幕檔案")
        else:
            path = filedialog.asksaveasfilename(initialdir=init, initialfile=suggested_name or "synced.srt")
        root.destroy()
        return True, (path or None)
    except Exception:
        return False, None


def create_app(initial_video: str | None = None, initial_subtitle: str | None = None) -> FastAPI:
    state = StudioState()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.cleanup()

    app = FastAPI(title="SubAlign Studio", version="0.1.0", lifespan=lifespan)
    app.state.studio = state

    if initial_video and Path(initial_video).is_file():
        try:
            vp = Path(initial_video).resolve()
            state.video_path = vp
            state.media_info = probe_media(vp)
        except Exception:
            pass
    if initial_subtitle and Path(initial_subtitle).is_file():
        try:
            sp = Path(initial_subtitle).resolve()
            state.subtitle_path = sp
            state.doc = parse_subtitle_file(sp)
        except Exception:
            pass

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> Response:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/capabilities")
    def capabilities() -> dict[str, Any]:
        return {
            "platform": sys.platform,
            "whisper": get_whisper_status(),
            "fps_presets": [{"label": lbl, "scale": sc} for lbl, sc in FPS_PRESETS],
            "has_native_dialog": bool(
                sys.platform.startswith("win")
                or shutil.which("zenity")
                or shutil.which("kdialog")
            ),
        }

    @app.get("/api/state")
    def get_full_state() -> dict[str, Any]:
        with state.lock:
            media_dict = asdict(state.media_info) if state.media_info else None
            siblings = _find_sibling_subtitles(state.video_path) if state.video_path else []
            return {
                "media": media_dict,
                "sibling_subtitles": siblings,
                "subtitle": _serialize_doc_state(state),
                "job": dict(state.job),
            }

    @app.get("/api/fs/roots")
    def fs_roots() -> dict[str, Any]:
        roots: list[dict[str, str]] = []
        home = Path.home()
        for label, p in [
            ("家目錄", home),
            ("下載", home / "Downloads"),
            ("影片", home / "Videos"),
            ("桌面", home / "Desktop"),
        ]:
            if p.exists():
                roots.append({"label": label, "path": str(p)})

        if sys.platform.startswith("win"):
            import string

            for letter in string.ascii_uppercase:
                drv = Path(f"{letter}:\\")
                if drv.exists():
                    roots.append({"label": f"{letter}: 磁碟", "path": str(drv)})
        else:
            for mnt_label, mnt_path in [("根目錄 /", Path("/")), ("/mnt", Path("/mnt")), ("/media", Path("/media"))]:
                if mnt_path.exists():
                    roots.append({"label": mnt_label, "path": str(mnt_path)})
            run_media = Path(f"/run/media/{os.environ.get('USER', '')}")
            if run_media.exists():
                for child in sorted(run_media.iterdir()):
                    if child.is_dir():
                        roots.append({"label": f"外接 {child.name}", "path": str(child)})

        return {"roots": roots, "cwd": str(home)}

    @app.get("/api/fs/list")
    def fs_list(path: str = Query(default=""), filter_kind: Literal["all", "video", "subtitle"] = "all") -> dict[str, Any]:
        target = Path(path).expanduser() if path else Path.home()
        if not target.exists():
            target = Path.home()
        if target.is_file():
            target = target.parent

        dirs: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            entries = list(target.iterdir())
        except PermissionError:
            raise HTTPException(status_code=403, detail="沒有權限讀取此資料夾")

        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry), "kind": "dir"})
                elif entry.is_file():
                    ext = entry.suffix.lower()
                    is_v = ext in VIDEO_EXTS
                    is_s = ext in SUB_EXTS
                    if filter_kind == "video" and not is_v:
                        continue
                    if filter_kind == "subtitle" and not is_s:
                        continue
                    if filter_kind == "all" and not (is_v or is_s):
                        continue
                    files.append(
                        {
                            "name": entry.name,
                            "path": str(entry),
                            "kind": "video" if is_v else "subtitle",
                            "size_bytes": entry.stat().st_size,
                        }
                    )
            except OSError:
                continue

        dirs.sort(key=lambda d: d["name"].lower())
        files.sort(key=lambda f: f["name"].lower())
        parent = str(target.parent) if target.parent != target else None
        return {"path": str(target), "parent": parent, "dirs": dirs, "files": files}

    @app.post("/api/dialog/pick")
    def dialog_pick(payload: DialogPickPayload) -> dict[str, Any]:
        init_dir = payload.initial_dir
        if not init_dir:
            with state.lock:
                if state.video_path:
                    init_dir = str(state.video_path.parent)
                elif state.subtitle_path:
                    init_dir = str(state.subtitle_path.parent)
        supported, picked = _run_native_file_dialog(payload.kind, init_dir, payload.suggested_name)
        return {"supported": supported, "path": picked}

    @app.post("/api/media/open")
    def open_media_by_path(payload: PathPayload) -> dict[str, Any]:
        p = Path(payload.path).expanduser()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"找不到影片檔案：{p}")
        try:
            info = probe_media(p)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"無法解析影片：{exc}")

        with state.lock:
            state.clear_temp_video()
            state.video_path = p.resolve()
            state.media_info = info
            state.audio_cache.clear()
            siblings = _find_sibling_subtitles(state.video_path)
        return {"media": asdict(info), "sibling_subtitles": siblings}

    @app.post("/api/media/upload")
    async def upload_media_file(file: UploadFile = File(...)) -> dict[str, Any]:
        safe_name = Path(file.filename or "video.mkv").name
        dest = state.temp_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        try:
            with dest.open("wb") as f:
                while chunk := await file.read(1024 * 1024):
                    f.write(chunk)
            info = probe_media(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"無法讀取上傳的影片：{exc}")

        with state.lock:
            state.clear_temp_video()
            state.video_path = dest
            state.video_is_temp = True
            state.media_info = info
            state.audio_cache.clear()
        return {"media": asdict(info), "sibling_subtitles": []}

    @app.post("/api/subtitle/open")
    def open_subtitle_by_path(payload: PathPayload) -> dict[str, Any]:
        p = Path(payload.path).expanduser()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"找不到字幕檔案：{p}")
        try:
            doc = parse_subtitle_file(p)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"無法解析字幕：{exc}")
        with state.lock:
            state.subtitle_path = p.resolve()
            state.doc = doc
            state.anchors = []
            state.last_alignment = None
            state.undo_stack.clear()
            state.redo_stack.clear()
            return _serialize_doc_state(state)

    @app.post("/api/subtitle/upload")
    async def upload_subtitle_file(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        safe_name = Path(file.filename or "subtitle.srt").name
        try:
            doc = parse_subtitle_bytes(raw, filename=safe_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"無法解析字幕：{exc}")
        with state.lock:
            state.subtitle_path = None
            state.doc = doc
            state.anchors = []
            state.last_alignment = None
            state.undo_stack.clear()
            state.redo_stack.clear()
            return _serialize_doc_state(state)

    @app.post("/api/subtitle/reference-open")
    def open_reference_by_path(payload: PathPayload) -> dict[str, Any]:
        p = Path(payload.path).expanduser()
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"找不到參考字幕：{p}")
        ref = parse_subtitle_file(p)
        with state.lock:
            state.ref_doc = ref
            return _serialize_doc_state(state)

    @app.post("/api/subtitle/reference-upload")
    async def upload_reference_file(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        safe_name = Path(file.filename or "reference.srt").name
        ref = parse_subtitle_bytes(raw, filename=safe_name)
        with state.lock:
            state.ref_doc = ref
            return _serialize_doc_state(state)

    @app.post("/api/subtitle/load-embedded")
    def load_embedded_track(payload: EmbeddedSubPayload) -> dict[str, Any]:
        with state.lock:
            vp = state.video_path
        if not vp:
            raise HTTPException(status_code=400, detail="請先載入影片檔案")
        try:
            extracted = extract_embedded_subtitle(vp, sub_index=payload.sub_index)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"擷取內嵌字幕失敗：{exc}")
        with state.lock:
            if payload.role == "target":
                state.subtitle_path = None
                state.doc = extracted
                state.anchors = []
                state.last_alignment = None
                state.undo_stack.clear()
                state.redo_stack.clear()
            else:
                state.ref_doc = extracted
            return _serialize_doc_state(state)

    @app.get("/api/waveform")
    def get_waveform(
        start_ms: int = Query(0, ge=0),
        end_ms: int = Query(30000, gt=0),
        width_px: int = Query(600, ge=60, le=2400),
        audio_index: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        with state.lock:
            vp = state.video_path
            cached = state.audio_cache.get(audio_index)
            media_dur = state.media_info.duration_ms if state.media_info else 0

        if not vp:
            return {"mins": [], "maxs": [], "speech": [], "start_ms": start_ms, "end_ms": end_ms}

        span_ms = max(500, end_ms - start_ms)

        if cached is not None and cached.waveform_max.size > 0:
            rate = cached.peak_rate_hz
            p0 = max(0, int(start_ms * rate / 1000))
            p1 = min(cached.waveform_max.size, max(p0 + 1, int(end_ms * rate / 1000)))
            seg_min = cached.waveform_min[p0:p1]
            seg_max = cached.waveform_max[p0:p1]

            v_rate = cached.vad_rate_hz
            v0 = max(0, int(start_ms * v_rate / 1000))
            v1 = min(cached.speech_prob.size, max(v0 + 1, int(end_ms * v_rate / 1000)))
            seg_vad = cached.speech_prob[v0:v1]
        else:
            # Instant local-window waveform extraction when full audio isn't cached yet
            pcm, actual_s = extract_audio_window(vp, start_ms, min(span_ms, 60_000), audio_index=audio_index)
            if pcm.size == 0:
                return {"mins": [0.0] * width_px, "maxs": [0.0] * width_px, "speech": [0.0] * width_px, "start_ms": start_ms, "end_ms": end_ms}
            local_vad = analyze_audio_array(pcm)
            seg_min = local_vad.waveform_min
            seg_max = local_vad.waveform_max
            seg_vad = local_vad.speech_prob

        # Downsample cleanly to width_px buckets
        def bucket_minmax(arr_min: np.ndarray, arr_max: np.ndarray, n_bins: int) -> tuple[list[float], list[float]]:
            if arr_max.size == 0:
                return [0.0] * n_bins, [0.0] * n_bins
            edges = np.linspace(0, arr_max.size, n_bins + 1, dtype=np.int32)
            out_min: list[float] = []
            out_max: list[float] = []
            for i in range(n_bins):
                a, b = int(edges[i]), int(edges[i + 1])
                if b <= a:
                    b = min(arr_max.size, a + 1)
                    a = max(0, b - 1)
                out_min.append(round(float(arr_min[a:b].min()) / 127.0, 3))
                out_max.append(round(float(arr_max[a:b].max()) / 127.0, 3))
            return out_min, out_max

        def bucket_mean(arr: np.ndarray, n_bins: int) -> list[float]:
            if arr.size == 0:
                return [0.0] * n_bins
            edges = np.linspace(0, arr.size, n_bins + 1, dtype=np.int32)
            out: list[float] = []
            for i in range(n_bins):
                a, b = int(edges[i]), int(edges[i + 1])
                if b <= a:
                    b = min(arr.size, a + 1)
                    a = max(0, b - 1)
                out.append(round(float(arr[a:b].mean()), 3))
            return out

        mins, maxs = bucket_minmax(seg_min, seg_max, width_px)
        speech = bucket_mean(seg_vad, width_px)
        return {
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": media_dur,
            "cached_full": cached is not None,
            "mins": mins,
            "maxs": maxs,
            "speech": speech,
        }

    @app.get("/api/preview/wav")
    def preview_wav(
        start_ms: int = Query(0, ge=0),
        duration_ms: int = Query(10000, ge=1000, le=30000),
        audio_index: int = Query(0, ge=0),
    ) -> Response:
        with state.lock:
            vp = state.video_path
        if not vp:
            raise HTTPException(status_code=400, detail="尚未載入影片")
        wav_bytes, actual_start_ms = render_preview_wav(vp, start_ms, duration_ms, audio_index=audio_index)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Clip-Start-Ms": str(actual_start_ms),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/preview/mp4")
    def preview_mp4(
        start_ms: int = Query(0, ge=0),
        duration_ms: int = Query(9000, ge=1000, le=20000),
        audio_index: int = Query(0, ge=0),
    ) -> Response:
        with state.lock:
            vp = state.video_path
        if not vp:
            raise HTTPException(status_code=400, detail="尚未載入影片")
        mp4_bytes, actual_start_ms = render_preview_mp4(vp, start_ms, duration_ms, audio_index=audio_index)
        is_wav = mp4_bytes[:4] == b"RIFF"
        return Response(
            content=mp4_bytes,
            media_type="audio/wav" if is_wav else "video/mp4",
            headers={
                "X-Clip-Start-Ms": str(actual_start_ms),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/media/stream")
    def stream_direct_media(request: Request) -> Response:
        with state.lock:
            vp = state.video_path
        if not vp or not vp.is_file():
            raise HTTPException(status_code=404, detail="找不到影片檔案")
        file_size = vp.stat().st_size
        mime, _ = mimetypes.guess_type(str(vp))
        mime = mime or "video/mp4"
        range_header = request.headers.get("range")
        if not range_header:
            return FileResponse(str(vp), media_type=mime)

        try:
            byte_range = range_header.strip().lower().removeprefix("bytes=")
            start_str, end_str = byte_range.split("-", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else min(file_size - 1, start + 2 * 1024 * 1024 - 1)
            end = min(end, file_size - 1)
        except Exception:
            start = 0
            end = min(file_size - 1, 2 * 1024 * 1024 - 1)

        length = max(0, end - start + 1)

        def iter_range() -> Any:
            with vp.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(
            iter_range(),
            status_code=206,
            media_type=mime,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
            },
        )

    @app.post("/api/align/start")
    def start_alignment(payload: AlignStartPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="請先載入需要調整的中文字幕檔案")
            if state.job["running"]:
                raise HTTPException(status_code=409, detail="對齊任務正在執行中，請稍候")
            if payload.engine in ("audio_vad", "whisper") and state.video_path is None:
                raise HTTPException(status_code=400, detail="使用音訊/AI 對齊請先載入影片檔案")
            if payload.engine == "reference" and payload.ref_sub_index is None and state.ref_doc is None:
                raise HTTPException(status_code=400, detail="請先選擇影片內嵌字幕軌道或上傳參考字幕")

            job_id = uuid.uuid4().hex[:10]
            state.job = {
                "id": job_id,
                "running": True,
                "progress": 2.0,
                "message": "準備中…",
                "error": None,
                "result": None,
            }

        def worker() -> None:
            def set_prog(pct: float, msg: str) -> None:
                with state.lock:
                    state.job["progress"] = round(float(pct), 1)
                    state.job["message"] = msg

            try:
                with state.lock:
                    vp = state.video_path
                    doc = state.doc
                    info = state.media_info
                    cached_vad = state.audio_cache.get(payload.audio_index)
                    ref_doc = state.ref_doc

                assert doc is not None

                if payload.engine == "reference":
                    if payload.ref_sub_index is not None and vp is not None:
                        set_prog(20.0, f"擷取內嵌字幕軌道 #{payload.ref_sub_index}…")
                        ref_doc = extract_embedded_subtitle(vp, sub_index=payload.ref_sub_index)
                        with state.lock:
                            state.ref_doc = ref_doc
                    assert ref_doc is not None
                    set_prog(55.0, "比對參考字幕結構與時間軸…")
                    with state.lock:
                        state.push_undo()
                        res = align_document_to_reference_subtitle(
                            doc,
                            ref_doc,
                            detect_fps=payload.detect_fps,
                            detect_cuts=payload.detect_cuts,
                        )
                        state.last_alignment = res
                        state.anchors = list(res.anchors)
                    set_prog(100.0, "完成")

                elif payload.engine == "whisper":
                    assert vp is not None and info is not None
                    if cached_vad is None and payload.whisper_scan == "quick":
                        set_prog(5.0, "快速預掃影片音訊能量分布…")
                        cached_vad = analyze_media_audio(
                            vp,
                            audio_index=payload.audio_index,
                            progress_cb=lambda p: set_prog(5.0 + p * 0.25, f"預掃音訊分布 ({p:.0f}%)…"),
                        )
                        with state.lock:
                            state.audio_cache[payload.audio_index] = cached_vad

                    with state.lock:
                        state.push_undo()
                    res = run_whisper_alignment(
                        vp,
                        doc,
                        duration_ms=info.duration_ms or (cached_vad.duration_ms if cached_vad else doc.orig_duration_ms()),
                        audio_index=payload.audio_index,
                        model_size=payload.whisper_model,
                        scan_mode=payload.whisper_scan,
                        language=payload.whisper_lang,
                        detect_fps=payload.detect_fps,
                        detect_cuts=payload.detect_cuts,
                        audio_analysis=cached_vad,
                        progress_cb=lambda p, m: set_prog(30.0 + p * 0.68 if payload.whisper_scan == "quick" else p, m),
                    )
                    with state.lock:
                        state.last_alignment = res
                        state.anchors = list(res.anchors)
                    set_prog(100.0, "完成")

                else:
                    # Default: Model-free DSP Speech-Band VAD
                    assert vp is not None
                    if cached_vad is None:
                        cached_vad = analyze_media_audio(
                            vp,
                            audio_index=payload.audio_index,
                            progress_cb=lambda p: set_prog(p * 0.78, f"分析影片人聲時間軸 ({p:.0f}%)…"),
                        )
                        with state.lock:
                            state.audio_cache[payload.audio_index] = cached_vad
                    else:
                        set_prog(75.0, "使用已快取音訊人聲曲線…")

                    set_prog(85.0, "計算多幀率 FFT 互相關與斷點對齊…")
                    with state.lock:
                        state.push_undo()
                        res = align_document_to_signal(
                            doc,
                            cached_vad.speech_prob,
                            duration_ms=cached_vad.duration_ms,
                            mode_name="audio_vad",
                            detect_fps=payload.detect_fps,
                            detect_cuts=payload.detect_cuts,
                        )
                        state.last_alignment = res
                    set_prog(100.0, "完成")

                with state.lock:
                    state.job["running"] = False
                    state.job["result"] = asdict(state.last_alignment) if state.last_alignment else None

            except Exception as exc:
                with state.lock:
                    state.job["running"] = False
                    state.job["error"] = str(exc)
                    state.job["message"] = f"失敗：{exc}"

        state.executor.submit(worker)
        return {"job_id": job_id, "started": True}

    @app.get("/api/align/status")
    def align_status() -> dict[str, Any]:
        with state.lock:
            out = {"job": dict(state.job)}
            if not state.job["running"] and state.doc is not None:
                out["subtitle"] = _serialize_doc_state(state)
            return out

    @app.post("/api/edit/nudge")
    def edit_nudge(payload: NudgePayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            apply_affine(
                state.doc,
                scale=1.0,
                offset_ms=float(payload.delta_ms),
                from_original=False,
                start_idx=max(0, payload.start_cue_idx),
                end_idx=payload.end_cue_idx,
            )
            return _serialize_doc_state(state)

    @app.post("/api/edit/cue")
    def edit_cue(payload: CueEditPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            idx = payload.index - 1
            if idx < 0 or idx >= len(state.doc.cues):
                raise HTTPException(status_code=404, detail="找不到指定字幕行")
            state.push_undo()
            cue = state.doc.cues[idx]
            delta = payload.start_ms - cue.start_ms
            if payload.scope == "single":
                cue.start_ms = max(0, payload.start_ms)
                cue.end_ms = max(cue.start_ms + 50, payload.end_ms)
            elif payload.scope == "from_here":
                apply_affine(state.doc, 1.0, float(delta), from_original=False, start_idx=idx)
            else:
                apply_affine(state.doc, 1.0, float(delta), from_original=False, start_idx=0)
            if payload.text is not None:
                cue.text = payload.text
                if state.doc.format in ("ass", "ssa"):
                    cue.raw_payload = payload.text.replace("\n", "\\N")
                else:
                    cue.raw_payload = payload.text
            return _serialize_doc_state(state)

    @app.post("/api/edit/affine")
    def edit_affine(payload: AffinePayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            apply_affine(state.doc, scale=payload.scale, offset_ms=payload.offset_ms, from_original=payload.from_original)
            return _serialize_doc_state(state)

    @app.post("/api/edit/segments")
    def edit_segments(payload: SegmentsEditPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            segs = [
                SyncSegment(
                    start_cue_idx=s.start_cue_idx,
                    end_cue_idx=s.end_cue_idx,
                    scale=s.scale,
                    offset_ms=s.offset_ms,
                    label=s.label,
                )
                for s in payload.segments
            ]
            apply_segments(state.doc, segs)
            if state.last_alignment and len(state.last_alignment.segments) == len(segs):
                for rep, seg in zip(state.last_alignment.segments, segs):
                    rep.scale = seg.scale
                    rep.offset_ms = round(seg.offset_ms, 1)
            return _serialize_doc_state(state)

    @app.post("/api/edit/anchors")
    def edit_anchors(payload: AnchorsPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            state.anchors = [
                AnchorPoint(orig_ms=a.orig_ms, target_ms=a.target_ms, cue_index=a.cue_index, label=a.label)
                for a in payload.anchors
            ]
            state.anchor_mode = payload.mode
            scale, offset = apply_anchors(state.doc, state.anchors, mode=payload.mode)
            state.last_alignment = AlignmentResult(
                mode="manual_anchors",
                summary=f"已依 {len(state.anchors)} 個手動錨點完成校準（倍速 {scale:.6f}x，偏移 {offset:+.0f} ms）",
                scale=scale,
                offset_ms=round(offset, 1),
                fps_label=f"{scale:.6f}x",
                confidence=100.0 if state.anchors else 0.0,
                speech_overlap_f1=100.0 if state.anchors else 0.0,
                anchors=list(state.anchors),
            )
            return _serialize_doc_state(state)

    @app.post("/api/edit/fix-overlaps")
    def edit_fix_overlaps(payload: FixOverlapsPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            fixed = fix_overlaps(state.doc, min_gap_ms=payload.min_gap_ms, min_duration_ms=payload.min_duration_ms)
            out = _serialize_doc_state(state)
            out["fixed_count"] = fixed
            return out

    @app.post("/api/edit/reset")
    def edit_reset() -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            state.push_undo()
            reset_to_original(state.doc)
            state.anchors = []
            state.last_alignment = None
            return _serialize_doc_state(state)

    @app.post("/api/edit/undo")
    def edit_undo() -> dict[str, Any]:
        with state.lock:
            if state.doc is None or not state.undo_stack:
                raise HTTPException(status_code=400, detail="沒有可復原的操作")
            state.redo_stack.append(_snapshot_doc(state.doc, state.anchors))
            snap = state.undo_stack.pop()
            state.anchors = _restore_snapshot(state.doc, snap)
            return _serialize_doc_state(state)

    @app.post("/api/edit/redo")
    def edit_redo() -> dict[str, Any]:
        with state.lock:
            if state.doc is None or not state.redo_stack:
                raise HTTPException(status_code=400, detail="沒有可重做的操作")
            state.undo_stack.append(_snapshot_doc(state.doc, state.anchors))
            snap = state.redo_stack.pop()
            state.anchors = _restore_snapshot(state.doc, snap)
            return _serialize_doc_state(state)

    @app.post("/api/export/save")
    def export_save(payload: ExportPayload) -> dict[str, Any]:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            if not payload.save_path:
                raise HTTPException(status_code=400, detail="請提供儲存路徑")
            target_fmt = None if payload.target_format == "original" else payload.target_format
            data = export_subtitle_bytes(
                state.doc,
                target_format=target_fmt,
                encoding=payload.encoding,
                preserve_tags=payload.preserve_tags,
            )

        out_path = Path(payload.save_path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if payload.create_backup and out_path.exists():
            bak = out_path.with_suffix(out_path.suffix + ".bak")
            shutil.copy2(out_path, bak)
        out_path.write_bytes(data)
        return {"saved": True, "path": str(out_path), "bytes": len(data)}

    @app.post("/api/export/download")
    def export_download(payload: ExportPayload) -> Response:
        with state.lock:
            if state.doc is None:
                raise HTTPException(status_code=400, detail="尚未載入字幕")
            target_fmt = None if payload.target_format == "original" else payload.target_format
            ext = target_fmt or state.doc.format
            base_stem = (
                state.video_path.stem
                if state.video_path
                else Path(state.doc.source_name or "subtitle").stem
            )
            filename = f"{base_stem}.synced.{ext}"
            data = export_subtitle_bytes(
                state.doc,
                target_format=target_fmt,
                encoding=payload.encoding,
                preserve_tags=payload.preserve_tags,
            )
        from urllib.parse import quote

        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"
            },
        )

    return app
