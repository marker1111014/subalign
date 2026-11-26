from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import io
from pathlib import Path
import struct
from typing import Callable

import av
import numpy as np

from subalign.subtitles import SubtitleCue, SubtitleDocument, classify_dialogue, clean_subtitle_text
from subalign.vad import SAMPLE_RATE, AudioAnalysis, StreamingVadAnalyzer


TEXT_SUB_CODECS = {"srt", "subrip", "ass", "ssa", "mov_text", "webvtt", "text"}
BROWSER_NATIVE_CONTAINERS = {"mov,mp4,m4a,3gp,3g2,mj2", "webm", "matroska,webm"}
BROWSER_NATIVE_VIDEO = {"h264", "vp8", "vp9", "av1"}
BROWSER_NATIVE_AUDIO = {"aac", "mp3", "opus", "vorbis", "flac"}


@dataclass
class AudioStreamInfo:
    audio_index: int
    stream_index: int
    codec: str
    language: str
    title: str
    channels: int
    sample_rate: int


@dataclass
class SubtitleStreamInfo:
    sub_index: int
    stream_index: int
    codec: str
    language: str
    title: str
    is_text: bool


@dataclass
class MediaInfo:
    path: str
    filename: str
    file_size_bytes: int
    duration_ms: int
    format_name: str
    has_video: bool
    video_codec: str
    width: int
    height: int
    fps: float
    browser_direct_play: bool
    audio_streams: list[AudioStreamInfo] = field(default_factory=list)
    subtitle_streams: list[SubtitleStreamInfo] = field(default_factory=list)


def probe_media(path: str | Path) -> MediaInfo:
    p = Path(path)
    size = p.stat().st_size if p.exists() else 0
    with av.open(str(p), mode="r") as container:
        duration_ms = 0
        if container.duration is not None:
            duration_ms = max(0, int(round(container.duration / av.time_base * 1000.0)))

        v_streams = list(container.streams.video)
        has_video = len(v_streams) > 0
        v_codec = ""
        width = 0
        height = 0
        fps = 0.0
        if has_video:
            vs = v_streams[0]
            v_codec = vs.codec_context.name or ""
            width = vs.codec_context.width or 0
            height = vs.codec_context.height or 0
            rate = vs.average_rate or vs.guessed_rate
            if rate:
                try:
                    fps = round(float(rate), 3)
                except Exception:
                    fps = 0.0
            if duration_ms == 0 and vs.duration and vs.time_base:
                duration_ms = max(0, int(round(vs.duration * float(vs.time_base) * 1000.0)))

        audio_infos: list[AudioStreamInfo] = []
        for idx, aus in enumerate(container.streams.audio):
            meta = aus.metadata or {}
            audio_infos.append(
                AudioStreamInfo(
                    audio_index=idx,
                    stream_index=aus.index,
                    codec=aus.codec_context.name or "unknown",
                    language=meta.get("language", meta.get("LANGUAGE", "und")),
                    title=meta.get("title", meta.get("TITLE", "")),
                    channels=aus.codec_context.channels or 2,
                    sample_rate=aus.codec_context.sample_rate or 48000,
                )
            )

        sub_infos: list[SubtitleStreamInfo] = []
        for idx, ss in enumerate(container.streams.subtitles):
            meta = ss.metadata or {}
            cname = (ss.codec_context.name or "unknown").lower()
            sub_infos.append(
                SubtitleStreamInfo(
                    sub_index=idx,
                    stream_index=ss.index,
                    codec=cname,
                    language=meta.get("language", meta.get("LANGUAGE", "und")),
                    title=meta.get("title", meta.get("TITLE", "")),
                    is_text=cname in TEXT_SUB_CODECS,
                )
            )

        fmt_name = container.format.name or ""
        ext = p.suffix.lower()
        direct_play = (
            has_video
            and ext in (".mp4", ".m4v", ".webm")
            and v_codec in BROWSER_NATIVE_VIDEO
            and (not audio_infos or audio_infos[0].codec in BROWSER_NATIVE_AUDIO)
        )

        return MediaInfo(
            path=str(p),
            filename=p.name,
            file_size_bytes=size,
            duration_ms=duration_ms,
            format_name=fmt_name,
            has_video=has_video,
            video_codec=v_codec,
            width=width,
            height=height,
            fps=fps,
            browser_direct_play=direct_play,
            audio_streams=audio_infos,
            subtitle_streams=sub_infos,
        )


def extract_embedded_subtitle(path: str | Path, sub_index: int = 0) -> SubtitleDocument:
    p = Path(path)
    with av.open(str(p), mode="r") as container:
        sub_streams = list(container.streams.subtitles)
        if sub_index < 0 or sub_index >= len(sub_streams):
            raise ValueError(f"找不到內嵌字幕軌道 #{sub_index}")
        stream = sub_streams[sub_index]
        cname = (stream.codec_context.name or "").lower()
        if cname not in TEXT_SUB_CODECS:
            raise ValueError(f"軌道 #{sub_index} ({cname}) 為圖片式字幕，僅支援文字字幕軌道")

        fmt = "ass" if cname in ("ass", "ssa") else ("vtt" if cname == "webvtt" else "srt")
        cues: list[SubtitleCue] = []

        for pkt in container.demux(stream):
            if pkt.dts is None and pkt.pts is None:
                continue
            pts_val = pkt.pts if pkt.pts is not None else pkt.dts
            tb = float(pkt.time_base) if pkt.time_base else 0.001
            start_ms = max(0, int(round(pts_val * tb * 1000.0)))
            dur_ms = int(round((pkt.duration or 0) * tb * 1000.0))
            if dur_ms <= 0:
                dur_ms = 2000
            end_ms = start_ms + dur_ms

            try:
                decoded = pkt.decode()
            except Exception:
                decoded = []

            for item in decoded:
                raw_ass = getattr(item, "ass", b"")
                raw_dialogue = getattr(item, "dialogue", b"")
                raw_text = getattr(item, "text", b"")

                style = "Default"
                raw_payload = ""
                if raw_ass:
                    ass_str = raw_ass.decode("utf-8", errors="replace") if isinstance(raw_ass, bytes) else str(raw_ass)
                    # AssSubtitle.ass format: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
                    parts = ass_str.split(",", 8)
                    if len(parts) == 9:
                        style = parts[2].strip() or "Default"
                        raw_payload = parts[8]
                    else:
                        raw_payload = ass_str
                elif raw_dialogue:
                    raw_payload = (
                        raw_dialogue.decode("utf-8", errors="replace")
                        if isinstance(raw_dialogue, bytes)
                        else str(raw_dialogue)
                    )
                elif raw_text:
                    raw_payload = (
                        raw_text.decode("utf-8", errors="replace")
                        if isinstance(raw_text, bytes)
                        else str(raw_text)
                    )

                if not raw_payload.strip():
                    continue
                clean = clean_subtitle_text(raw_payload, fmt)
                if not clean.strip():
                    continue

                cues.append(
                    SubtitleCue(
                        index=len(cues) + 1,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        orig_start_ms=start_ms,
                        orig_end_ms=end_ms,
                        text=clean,
                        raw_payload=raw_payload,
                        orig_raw_payload=raw_payload,
                        style=style,
                        is_dialogue=classify_dialogue(clean, raw_payload, style, start_ms, end_ms),
                    )
                )

        # Sort by start_ms and resolve missing packet durations
        cues.sort(key=lambda c: (c.start_ms, c.end_ms))
        for i, cue in enumerate(cues):
            cue.index = i + 1

        meta = stream.metadata or {}
        lang = meta.get("language", "und")
        return SubtitleDocument(
            format=fmt,
            encoding="utf-8",
            newline="\n",
            cues=cues,
            source_name=f"{p.name} [Track {sub_index}: {lang}]",
        )


def analyze_media_audio(
    path: str | Path,
    audio_index: int = 0,
    progress_cb: Callable[[float], None] | None = None,
) -> AudioAnalysis:
    analyzer = StreamingVadAnalyzer()
    with av.open(str(path), mode="r") as container:
        audio_streams = list(container.streams.audio)
        if audio_index < 0 or audio_index >= len(audio_streams):
            raise ValueError(f"找不到音軌 #{audio_index}")
        stream = audio_streams[audio_index]
        stream.thread_type = "AUTO"
        total_sec = (container.duration / av.time_base) if container.duration else 0.0

        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        last_pct = -1.0

        for packet in container.demux(stream):
            for frame in packet.decode():
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    if arr.size:
                        analyzer.feed(arr.reshape(-1))
                if progress_cb and total_sec > 0 and frame.time is not None:
                    pct = min(99.0, max(0.0, (frame.time / total_sec) * 100.0))
                    if pct - last_pct >= 2.0:
                        last_pct = pct
                        progress_cb(pct)

        # Flush resampler
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            if arr.size:
                analyzer.feed(arr.reshape(-1))

    if progress_cb:
        progress_cb(100.0)
    return analyzer.finalize()


def extract_audio_window(
    path: str | Path,
    start_ms: int,
    duration_ms: int,
    audio_index: int = 0,
) -> tuple[np.ndarray, int]:
    """Decode [start_ms, start_ms + duration_ms] as 16kHz mono float32 and exact actual_start_ms."""
    start_ms = max(0, int(start_ms))
    end_ms = start_ms + max(500, int(duration_ms))

    with av.open(str(path), mode="r") as container:
        audio_streams = list(container.streams.audio)
        if audio_index < 0 or audio_index >= len(audio_streams):
            raise ValueError(f"找不到音軌 #{audio_index}")
        stream = audio_streams[audio_index]
        stream.thread_type = "AUTO"

        seek_us = max(0, (start_ms - 500) * 1000)
        try:
            container.seek(seek_us, backward=True, any_frame=False)
        except Exception:
            pass

        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        actual_start_ms: int | None = None

        for packet in container.demux(stream):
            for frame in packet.decode():
                ts_ms = (
                    int(round(frame.pts * float(frame.time_base) * 1000.0))
                    if frame.pts is not None and frame.time_base is not None
                    else start_ms
                )
                frame_dur_ms = int(round(frame.samples / (frame.sample_rate or SAMPLE_RATE) * 1000.0))
                if ts_ms + frame_dur_ms < start_ms:
                    continue
                if ts_ms > end_ms:
                    break

                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray().reshape(-1)
                    if arr.size == 0:
                        continue
                    # Trim initial samples cleanly if frame straddles start_ms
                    if actual_start_ms is None:
                        if ts_ms < start_ms:
                            skip = int(round((start_ms - ts_ms) * SAMPLE_RATE / 1000.0))
                            if skip >= arr.size:
                                continue
                            arr = arr[skip:]
                            actual_start_ms = start_ms
                        else:
                            actual_start_ms = ts_ms
                    chunks.append(arr.copy())
            else:
                continue
            break

        for rf in resampler.resample(None):
            arr = rf.to_ndarray().reshape(-1)
            if arr.size:
                chunks.append(arr.copy())

    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    max_samples = int(round(duration_ms * SAMPLE_RATE / 1000.0))
    if pcm.size > max_samples:
        pcm = pcm[:max_samples]
    return pcm, (actual_start_ms if actual_start_ms is not None else start_ms)


def _encode_wav_bytes(samples_f32: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    pcm16 = np.clip(np.round(samples_f32 * 32767.0), -32768, 32767).astype("<i2")
    raw_pcm = pcm16.tobytes()
    data_size = len(raw_pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,          # PCM
        1,          # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + raw_pcm


def render_preview_wav(
    path: str | Path,
    start_ms: int,
    duration_ms: int = 12000,
    audio_index: int = 0,
) -> tuple[bytes, int]:
    pcm, actual_start_ms = extract_audio_window(path, start_ms, duration_ms, audio_index=audio_index)
    return _encode_wav_bytes(pcm, SAMPLE_RATE), actual_start_ms


def render_preview_mp4(
    path: str | Path,
    start_ms: int,
    duration_ms: int = 10000,
    audio_index: int = 0,
    max_width: int = 720,
) -> tuple[bytes, int]:
    """Transcode a short browser-playable fragmented MP4 snippet with exact start timestamp."""
    start_ms = max(0, int(start_ms))
    end_ms = start_ms + max(1000, int(duration_ms))

    with av.open(str(path), mode="r") as inp:
        v_streams = list(inp.streams.video)
        a_streams = list(inp.streams.audio)
        if not v_streams:
            wav_bytes, actual_s = render_preview_wav(path, start_ms, duration_ms, audio_index=audio_index)
            return wav_bytes, actual_s

        in_v = v_streams[0]
        in_v.thread_type = "AUTO"
        in_a = a_streams[audio_index] if 0 <= audio_index < len(a_streams) else (a_streams[0] if a_streams else None)

        src_w = in_v.codec_context.width or 640
        src_h = in_v.codec_context.height or 360
        if src_w > max_width:
            out_w = max_width - (max_width % 2)
            out_h = max(2, int(round(src_h * out_w / max(1, src_w))))
            out_h -= out_h % 2
        else:
            out_w = max(2, src_w - (src_w % 2))
            out_h = max(2, src_h - (src_h % 2))

        seek_us = max(0, (start_ms - 1000) * 1000)
        try:
            inp.seek(seek_us, backward=True, any_frame=False)
        except Exception:
            pass

        out_buf = io.BytesIO()
        out = av.open(
            out_buf,
            mode="w",
            format="mp4",
            options={"movflags": "frag_keyframe+empty_moov+default_base_moof"},
        )
        ov = out.add_stream("libx264", rate=24)
        ov.width = out_w
        ov.height = out_h
        ov.pix_fmt = "yuv420p"
        ov.time_base = Fraction(1, 1000)
        ov.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "25"}

        oa = None
        resampler = None
        if in_a is not None:
            oa = out.add_stream("aac", rate=44100)
            oa.layout = "stereo"
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=44100)

        demux_streams = [in_v] + ([in_a] if in_a is not None else [])
        base_ts_ms: int | None = None
        last_v_pts = -1
        audio_sample_cursor = 0

        for pkt in inp.demux(*demux_streams):
            if pkt.dts is None and pkt.pts is None:
                continue
            is_video = pkt.stream.index == in_v.index
            for frame in pkt.decode():
                ts_ms = (
                    int(round(frame.pts * float(frame.time_base) * 1000.0))
                    if frame.pts is not None and frame.time_base is not None
                    else start_ms
                )
                if ts_ms > end_ms + 300:
                    break

                if is_video:
                    if ts_ms < start_ms - 50:
                        continue
                    if base_ts_ms is None:
                        base_ts_ms = ts_ms
                    rel_pts = max(last_v_pts + 1, ts_ms - base_ts_ms)
                    last_v_pts = rel_pts
                    rf = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                    rf.pts = rel_pts
                    rf.time_base = Fraction(1, 1000)
                    for op in ov.encode(rf):
                        out.mux(op)
                elif oa is not None and resampler is not None:
                    if base_ts_ms is None or ts_ms + 40 < base_ts_ms:
                        continue
                    for af in resampler.resample(frame):
                        if af.samples == 0:
                            continue
                        af.pts = audio_sample_cursor
                        af.time_base = Fraction(1, 44100)
                        audio_sample_cursor += af.samples
                        for op in oa.encode(af):
                            out.mux(op)
            else:
                continue
            break

        for op in ov.encode(None):
            out.mux(op)
        if oa is not None:
            if resampler is not None:
                for af in resampler.resample(None):
                    af.pts = audio_sample_cursor
                    af.time_base = Fraction(1, 44100)
                    audio_sample_cursor += af.samples
                    for op in oa.encode(af):
                        out.mux(op)
            for op in oa.encode(None):
                out.mux(op)
        out.close()

    return out_buf.getvalue(), (base_ts_ms if base_ts_ms is not None else start_ms)
