import io
from pathlib import Path
import struct

import av
import numpy as np

from subalign.aligner import align_document_to_reference_subtitle, align_document_to_signal
from subalign.media import (
    analyze_media_audio,
    extract_embedded_subtitle,
    probe_media,
    render_preview_mp4,
    render_preview_wav,
)
from subalign.subtitles import SubtitleCue, SubtitleDocument


def _build_test_mkv(path: Path, shift_ms: int = 2600) -> list[tuple[int, int]]:
    # Spoken dialogue intervals inside a 14-second MKV movie
    intervals = [
        (1200, 2800),
        (3500, 5200),
        (6100, 8200),
        (9200, 11400),
        (12000, 13400),
    ]
    total_sec = 15

    # Build embedded SRT stream packets
    srt_lines = []
    for i, (s, e) in enumerate(intervals, start=1):
        s_s, s_ms = divmod(s, 1000)
        e_s, e_ms = divmod(e, 1000)
        srt_lines.append(f"{i}\n00:00:{s_s:02d},{s_ms:03d} --> 00:00:{e_s:02d},{e_ms:03d}\nEnglish cue {i}\n")
    srt_bytes = "\n".join(srt_lines).encode("utf-8")
    srt_in = av.open(io.BytesIO(srt_bytes), format="srt")
    srt_in_stream = srt_in.streams.subtitles[0]

    with av.open(str(path), mode="w", format="matroska") as out:
        vs = out.add_stream("libx264", rate=24)
        vs.width = 160
        vs.height = 90
        vs.pix_fmt = "yuv420p"

        aus = out.add_stream("aac", rate=16000)
        aus.layout = "mono"

        sstream = out.add_stream_from_template(srt_in_stream)
        sstream.metadata["language"] = "eng"
        sstream.metadata["title"] = "English Subtitles"

        for i in range(total_sec * 24):
            f = av.VideoFrame(160, 90, "yuv420p")
            f.pts = i
            for p in vs.encode(f):
                out.mux(p)
        for p in vs.encode(None):
            out.mux(p)

        sr = 16000
        n = sr * total_sec
        t = np.arange(n, dtype=np.float32) / sr
        sig = 0.03 * np.sin(2 * np.pi * 110 * t)
        voice = (0.4 * np.sin(2 * np.pi * 420 * t) + 0.25 * np.sin(2 * np.pi * 920 * t)) * (
            0.55 + 0.45 * np.sin(2 * np.pi * 5 * t)
        )
        for s, e in intervals:
            sig[int(s * sr / 1000) : int(e * sr / 1000)] += voice[int(s * sr / 1000) : int(e * sr / 1000)]

        af = av.AudioFrame.from_ndarray(np.clip(sig, -1, 1).astype(np.float32).reshape(1, -1), format="flt", layout="mono")
        af.rate = sr
        af.pts = 0
        for p in aus.encode(af):
            out.mux(p)
        for p in aus.encode(None):
            out.mux(p)

        for pkt in srt_in.demux(srt_in_stream):
            if pkt.dts is None:
                continue
            pkt.stream = sstream
            out.mux(pkt)

    return intervals


def test_probe_extract_vad_and_preview_mkv(tmp_path: Path):
    mkv_path = tmp_path / "sample_movie.mkv"
    true_intervals = _build_test_mkv(mkv_path)

    info = probe_media(mkv_path)
    assert info.has_video is True
    assert info.width == 160
    assert info.height == 90
    assert info.browser_direct_play is False
    assert len(info.audio_streams) == 1
    assert len(info.subtitle_streams) == 1
    assert info.subtitle_streams[0].is_text is True
    assert info.subtitle_streams[0].language == "eng"

    # Extract embedded reference subtitle
    ref_doc = extract_embedded_subtitle(mkv_path, sub_index=0)
    assert len(ref_doc.cues) == 5
    assert abs(ref_doc.cues[0].start_ms - 1200) <= 10
    assert "English cue 1" in ref_doc.cues[0].text

    # Analyze audio streaming VAD & peaks
    vad = analyze_media_audio(mkv_path, audio_index=0)
    assert vad.duration_ms >= 14000
    assert vad.speech_prob.size > 600
    assert vad.waveform_max.size > 1200

    # Out-of-sync Chinese subtitle shifted early by -2100ms (Wait: shifted +2100ms so align needs -2100ms? Let's test early: s-1000 -> needs +1000ms)
    # Use shifted by +1200ms in file -> needs -1200ms
    zh_cues = [
        SubtitleCue(
            index=i + 1,
            start_ms=s + 1200,
            end_ms=e + 1200,
            orig_start_ms=s + 1200,
            orig_end_ms=e + 1200,
            text=f"第 {i + 1} 句中文字幕",
            raw_payload=f"第 {i + 1} 句中文字幕",
            orig_raw_payload=f"第 {i + 1} 句中文字幕",
        )
        for i, (s, e) in enumerate(true_intervals)
    ]
    zh_doc = SubtitleDocument(format="srt", encoding="utf-8", newline="\n", cues=zh_cues)

    res_audio = align_document_to_signal(zh_doc, vad.speech_prob, vad.duration_ms, detect_fps=False, detect_cuts=False)
    assert abs(res_audio.offset_ms - (-1200.0)) <= 120.0

    # Align against extracted MKV subtitle track
    res_ref = align_document_to_reference_subtitle(zh_doc, ref_doc, detect_fps=False, detect_cuts=False)
    assert abs(zh_doc.cues[0].start_ms - 1200) <= 30

    # Preview WAV & fMP4 generation
    wav_bytes, actual_wav_s = render_preview_wav(mkv_path, start_ms=3000, duration_ms=4000)
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert abs(actual_wav_s - 3000) <= 100

    mp4_bytes, actual_mp4_s = render_preview_mp4(mkv_path, start_ms=3000, duration_ms=3000)
    assert len(mp4_bytes) > 1000
    assert b"ftyp" in mp4_bytes[:64]
    assert abs(actual_mp4_s - 3000) <= 300
