import numpy as np

from subalign.aligner import (
    align_document_to_reference_subtitle,
    align_document_to_signal,
    align_document_with_whisper_segments,
)
from subalign.subtitles import SubtitleCue, SubtitleDocument
from subalign.vad import SAMPLE_RATE, analyze_audio_array


def _make_doc(intervals_ms: list[tuple[int, int]], texts: list[str] | None = None) -> SubtitleDocument:
    cues = []
    for i, (s, e) in enumerate(intervals_ms):
        txt = texts[i] if texts else f"第 {i + 1} 句中文字幕"
        cues.append(
            SubtitleCue(
                index=i + 1,
                start_ms=s,
                end_ms=e,
                orig_start_ms=s,
                orig_end_ms=e,
                text=txt,
                raw_payload=txt,
                orig_raw_payload=txt,
            )
        )
    return SubtitleDocument(format="srt", encoding="utf-8", newline="\n", cues=cues)


def _synth_voice_audio(intervals_ms: list[tuple[int, int]], total_ms: int, with_bgm: bool = True) -> np.ndarray:
    n = int(total_ms * SAMPLE_RATE / 1000)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = np.zeros(n, dtype=np.float32)

    if with_bgm:
        # Steady low-freq bass + sustained orchestral pad + light broadband room noise
        sig += 0.14 * np.sin(2 * np.pi * 110 * t)
        sig += 0.08 * np.sin(2 * np.pi * 165 * t)
        rng = np.random.default_rng(42)
        sig += rng.normal(0.0, 0.015, size=n).astype(np.float32)

    # Syllabic modulated harmonic speech formants (400Hz + 850Hz + 1600Hz) inside dialogue windows
    syllable_env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.5 * t)
    voice = (
        0.35 * np.sin(2 * np.pi * 380 * t)
        + 0.25 * np.sin(2 * np.pi * 820 * t)
        + 0.15 * np.sin(2 * np.pi * 1550 * t)
    ) * syllable_env

    for s, e in intervals_ms:
        i0 = max(0, int(s * SAMPLE_RATE / 1000))
        i1 = min(n, int(e * SAMPLE_RATE / 1000))
        if i1 > i0:
            sig[i0:i1] += voice[i0:i1]
    return np.clip(sig, -1.0, 1.0)


def _generate_dialogue_pattern(count: int = 80, step_ms: int = 3800, start_ms: int = 12_000) -> list[tuple[int, int]]:
    rng = np.random.default_rng(123)
    out: list[tuple[int, int]] = []
    cur = start_ms
    for i in range(count):
        dur = int(rng.integers(1100, 2600))
        gap = int(rng.integers(700, 3200))
        if i in (25, 52):
            gap += 5500  # scene pause
        out.append((cur, cur + dur))
        cur += dur + gap
    return out


def test_vad_audio_positive_and_negative_offset_with_bgm():
    true_intervals = _generate_dialogue_pattern(count=55, start_ms=15_000)
    total_ms = true_intervals[-1][1] + 20_000
    audio = _synth_voice_audio(true_intervals, total_ms=total_ms, with_bgm=True)
    vad = analyze_audio_array(audio)

    # Case 1: Subtitle is 4.82s too early -> needs +4820ms shift
    early_intervals = [(s - 4820, e - 4820) for s, e in true_intervals]
    doc1 = _make_doc(early_intervals)
    res1 = align_document_to_signal(doc1, vad.speech_prob, vad.duration_ms, detect_fps=True, detect_cuts=False)
    assert abs(res1.offset_ms - 4820.0) <= 120.0
    assert abs(doc1.cues[10].start_ms - true_intervals[10][0]) <= 120

    # Case 2: Subtitle is 3.15s too late -> needs -3150ms shift
    late_intervals = [(s + 3150, e + 3150) for s, e in true_intervals]
    doc2 = _make_doc(late_intervals)
    res2 = align_document_to_signal(doc2, vad.speech_prob, vad.duration_ms, detect_fps=True, detect_cuts=False)
    assert abs(res2.offset_ms - (-3150.0)) <= 120.0
    assert abs(doc2.cues[10].start_ms - true_intervals[10][0]) <= 120


def test_fps_drift_plus_offset_25_to_23976():
    # 25-minute movie curve at 50Hz (pure signal test for fast 25m simulation)
    sub_intervals = _generate_dialogue_pattern(count=220, start_ms=20_000)
    fps_ratio = 25.0 / (24000.0 / 1001.0)  # ~1.0427083 -> >38s drift by end
    intro_shift = 2400

    true_intervals = [
        (int(round(s * fps_ratio + intro_shift)), int(round(e * fps_ratio + intro_shift)))
        for s, e in sub_intervals
    ]
    total_ms = true_intervals[-1][1] + 20_000
    n_frames = int(np.ceil(total_ms * 50 / 1000))
    target = np.zeros(n_frames, dtype=np.float32)
    for s, e in true_intervals:
        target[int(s * 50 / 1000) : int(e * 50 / 1000)] = 0.95

    doc = _make_doc(sub_intervals)
    res = align_document_to_signal(doc, target, duration_ms=total_ms, detect_fps=True, detect_cuts=True)

    assert abs(res.scale - fps_ratio) < 0.001
    # Check both beginning AND end cue accuracy
    assert abs(doc.cues[0].start_ms - true_intervals[0][0]) <= 120
    assert abs(doc.cues[-1].start_ms - true_intervals[-1][0]) <= 180


def test_piecewise_cut_detection():
    # First 40 cues shifted +1500ms, then an inserted 8.5s scene (+10000ms shift) for last 40 cues
    sub_intervals = _generate_dialogue_pattern(count=80, start_ms=10_000)
    # Ensure clean scene gap between cue 39 and 40
    split_idx = 40
    shift_after = [
        (s + 8000, e + 8000) if idx >= split_idx else (s, e)
        for idx, (s, e) in enumerate(sub_intervals)
    ]
    sub_doc = _make_doc(shift_after)
    # Reset orig timestamps on sub_doc to be the un-cut subtitle (shift_after is what's in sub, wait:
    # Let sub_doc be original theatrical subtitle, and movie be extended cut with +1500ms at start and +9800ms after cue 40!)
    sub_doc = _make_doc(sub_intervals)
    true_movie_intervals = []
    for idx, (s, e) in enumerate(sub_intervals):
        off = 1500 if idx < split_idx else 9800
        true_movie_intervals.append((s + off, e + off))

    total_ms = true_movie_intervals[-1][1] + 15_000
    n_frames = int(np.ceil(total_ms * 50 / 1000))
    target = np.zeros(n_frames, dtype=np.float32)
    for s, e in true_movie_intervals:
        target[int(s * 50 / 1000) : int(e * 50 / 1000)] = 1.0

    res = align_document_to_signal(sub_doc, target, duration_ms=total_ms, detect_fps=False, detect_cuts=True)
    assert len(res.segments) >= 2
    assert abs(sub_doc.cues[5].start_ms - true_movie_intervals[5][0]) <= 100
    assert abs(sub_doc.cues[65].start_ms - true_movie_intervals[65][0]) <= 100


def test_reference_subtitle_and_bilingual_anchors():
    base = _generate_dialogue_pattern(count=40, start_ms=8000)
    # Reference English MKV track shifted +3456ms (precision sub-frame offset!)
    ref_intervals = [(s + 3456, e + 3456) for s, e in base]
    en_texts = [f"Line number {i + 100} at station alpha" for i in range(40)]
    zh_bi_texts = [f"第 {i + 100} 號線在阿爾法站\nLine number {i + 100} at station alpha" for i in range(40)]

    ref_doc = _make_doc(ref_intervals, texts=en_texts)
    zh_doc = _make_doc(base, texts=zh_bi_texts)

    res = align_document_to_reference_subtitle(zh_doc, ref_doc)
    assert res.mode == "reference_subtitle"
    assert abs(zh_doc.cues[12].start_ms - ref_doc.cues[12].start_ms) <= 25
    assert len(res.anchors) >= 5


def test_whisper_segment_alignment():
    base = _generate_dialogue_pattern(count=30, start_ms=5000)
    whisper_segs = [
        (s - 2100, e - 2100, f"這是第 {i + 1} 句測試對話") for i, (s, e) in enumerate(base)
    ]
    zh_texts = [f"這是第 {i + 1} 句測試對話" for i in range(30)]
    doc = _make_doc(base, texts=zh_texts)

    res = align_document_with_whisper_segments(doc, whisper_segs, duration_ms=base[-1][1] + 5000)
    assert res.mode == "whisper_ai"
    assert abs(doc.cues[5].start_ms - whisper_segs[5][0]) <= 40
