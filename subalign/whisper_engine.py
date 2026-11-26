from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import numpy as np

from subalign.aligner import (
    AlignmentResult,
    align_document_to_signal,
    align_document_with_whisper_segments,
    build_intervals_activity_curve,
)
from subalign.media import extract_audio_window
from subalign.subtitles import SubtitleDocument
from subalign.vad import VAD_RATE_HZ, AudioAnalysis


def get_whisper_status() -> dict[str, object]:
    installed = importlib.util.find_spec("faster_whisper") is not None
    cuda = False
    if installed:
        try:
            import ctranslate2  # type: ignore

            cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            cuda = False
    return {
        "installed": installed,
        "cuda": cuda,
        "device": "cuda" if cuda else "cpu",
        "models": ["tiny", "base", "small"],
    }


def _pick_sample_windows(
    duration_ms: int,
    audio_analysis: AudioAnalysis | None,
    num_windows: int = 7,
    window_ms: int = 60_000,
) -> list[tuple[int, int]]:
    if duration_ms <= num_windows * window_ms:
        return [(0, duration_ms)]

    windows: list[tuple[int, int]] = []
    span = duration_ms - window_ms
    for i in range(num_windows):
        frac = (i + 0.5) / num_windows
        center_ms = int(round(frac * span + window_ms * 0.5))
        if audio_analysis is not None and audio_analysis.speech_prob.size > 0:
            # Nudge window slightly toward highest nearby VAD speech density
            rate = audio_analysis.vad_rate_hz
            lo = max(0, int((center_ms - window_ms * 0.6) * rate / 1000))
            hi = min(audio_analysis.speech_prob.size, int((center_ms + window_ms * 0.6) * rate / 1000))
            win_frames = int(window_ms * rate / 1000)
            if hi - lo > win_frames + 10:
                sub = audio_analysis.speech_prob[lo:hi]
                csum = np.concatenate(([0.0], np.cumsum(sub, dtype=np.float64)))
                best_off = int(np.argmax(csum[win_frames:] - csum[:-win_frames]))
                s_ms = int(round((lo + best_off) * 1000.0 / rate))
            else:
                s_ms = max(0, center_ms - window_ms // 2)
        else:
            s_ms = max(0, center_ms - window_ms // 2)
        e_ms = min(duration_ms, s_ms + window_ms)
        windows.append((s_ms, e_ms))
    return windows


def run_whisper_alignment(
    video_path: str | Path,
    doc: SubtitleDocument,
    duration_ms: int,
    audio_index: int = 0,
    model_size: str = "tiny",
    scan_mode: str = "quick",
    language: str | None = None,
    detect_fps: bool = True,
    detect_cuts: bool = True,
    audio_analysis: AudioAnalysis | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> AlignmentResult:
    status = get_whisper_status()
    if not status["installed"]:
        raise RuntimeError(
            "尚未安裝 Whisper AI 套件 (faster-whisper)。請執行 `pip install \"subalign[ai]\"` 或使用預設的免模型音訊/內嵌字幕對齊。"
        )

    from faster_whisper import WhisperModel  # type: ignore

    device = "cuda" if status["cuda"] else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    if progress_cb:
        progress_cb(5.0, f"載入本地 Whisper 模型 ({model_size}, {device})…")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    lang_arg = None if not language or language == "auto" else language

    all_segments: list[tuple[int, int, str]] = []

    if scan_mode == "full":
        # Process in 10-minute overlapping-safe chunks so RAM stays low on long movies
        chunk_ms = 600_000
        n_chunks = max(1, int(np.ceil(duration_ms / chunk_ms)))
        for idx in range(n_chunks):
            s_ms = idx * chunk_ms
            d_ms = min(chunk_ms, duration_ms - s_ms)
            if d_ms < 500:
                continue
            if progress_cb:
                pct = 10.0 + (idx / n_chunks) * 75.0
                progress_cb(pct, f"Whisper 全片掃描中 ({idx + 1}/{n_chunks})…")
            pcm, actual_s = extract_audio_window(video_path, s_ms, d_ms, audio_index=audio_index)
            if pcm.size < 1600:
                continue
            segs_iter, _ = model.transcribe(
                pcm,
                language=lang_arg,
                vad_filter=True,
                beam_size=1,
            )
            for seg in segs_iter:
                seg_s = actual_s + int(round(seg.start * 1000.0))
                seg_e = actual_s + int(round(seg.end * 1000.0))
                if seg_e > seg_s:
                    all_segments.append((seg_s, seg_e, seg.text.strip()))

        if progress_cb:
            progress_cb(90.0, "進行 AI 語意與分段對齊計算…")
        res = align_document_with_whisper_segments(
            doc,
            all_segments,
            duration_ms=duration_ms,
            detect_fps=detect_fps,
            detect_cuts=detect_cuts,
        )
        if progress_cb:
            progress_cb(100.0, "完成")
        return res

    # Quick Anchor Sampling Mode: transcribe sampled speech-rich windows
    windows = _pick_sample_windows(duration_ms, audio_analysis, num_windows=7, window_ms=60_000)
    sampled_masks = np.zeros(int(np.ceil(duration_ms * VAD_RATE_HZ / 1000.0)) + 4, dtype=bool)

    for idx, (s_ms, e_ms) in enumerate(windows):
        if progress_cb:
            pct = 12.0 + (idx / len(windows)) * 70.0
            progress_cb(pct, f"Whisper AI 語音採樣 ({idx + 1}/{len(windows)})…")
        pcm, actual_s = extract_audio_window(video_path, s_ms, e_ms - s_ms, audio_index=audio_index)
        if pcm.size < 1600:
            continue
        f0 = int(round(actual_s * VAD_RATE_HZ / 1000.0))
        f1 = min(sampled_masks.size, int(round((actual_s + (e_ms - s_ms)) * VAD_RATE_HZ / 1000.0)))
        sampled_masks[f0:f1] = True
        segs_iter, _ = model.transcribe(
            pcm,
            language=lang_arg,
            vad_filter=True,
            beam_size=1,
        )
        for seg in segs_iter:
            seg_s = actual_s + int(round(seg.start * 1000.0))
            seg_e = actual_s + int(round(seg.end * 1000.0))
            if seg_e > seg_s:
                all_segments.append((seg_s, seg_e, seg.text.strip()))

    if progress_cb:
        progress_cb(88.0, "融合 AI 純語音曲線與全片音訊波形…")

    whisper_curve = build_intervals_activity_curve(
        [(s, e) for s, e, _ in all_segments], duration_ms=duration_ms, rate_hz=VAD_RATE_HZ
    )
    if audio_analysis is not None and audio_analysis.speech_prob.size > 0:
        n = min(whisper_curve.size, audio_analysis.speech_prob.size)
        blended = audio_analysis.speech_prob[:n].copy()
        # Replace sampled regions with crisp AI speech-only intervals (eliminates BGM/SFX!)
        blended[sampled_masks[:n]] = whisper_curve[:n][sampled_masks[:n]]
        res = align_document_to_signal(
            doc,
            blended,
            duration_ms=duration_ms,
            mode_name="whisper_ai",
            detect_fps=detect_fps,
            detect_cuts=detect_cuts,
        )
        # Apply text-anchor polish from Whisper transcripts too
        if all_segments:
            res_text = align_document_with_whisper_segments(
                doc, all_segments, duration_ms=duration_ms, detect_fps=detect_fps, detect_cuts=detect_cuts, apply_result=False
            )
            if res_text.anchors:
                res.anchors = res_text.anchors
        res.summary = f"Whisper AI 混合採樣對齊完成（偏移 {res.offset_ms:+.0f} ms，{res.fps_label}）"
    else:
        res = align_document_with_whisper_segments(
            doc,
            all_segments,
            duration_ms=duration_ms,
            detect_fps=detect_fps,
            detect_cuts=detect_cuts,
        )

    if progress_cb:
        progress_cb(100.0, "完成")
    return res
