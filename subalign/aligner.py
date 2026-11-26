from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

import numpy as np

from subalign.subtitles import (
    AnchorPoint,
    SubtitleCue,
    SubtitleDocument,
    SyncSegment,
    apply_affine,
    apply_anchors,
    apply_segments,
)
from subalign.vad import VAD_RATE_HZ


_TOKEN_RE = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]")

FPS_PRESETS: list[tuple[str, float]] = [
    ("1:1 原速 (無 FPS 漂移)", 1.0),
    ("23.976 → 24.000 fps", 24.0 / (24000.0 / 1001.0)),
    ("24.000 → 23.976 fps", (24000.0 / 1001.0) / 24.0),
    ("23.976 → 25.000 fps (PAL)", 25.0 / (24000.0 / 1001.0)),
    ("25.000 (PAL) → 23.976 fps", (24000.0 / 1001.0) / 25.0),
    ("24.000 → 25.000 fps", 25.0 / 24.0),
    ("25.000 → 24.000 fps", 24.0 / 25.0),
]


@dataclass
class AlignmentSegmentReport:
    start_cue_idx: int
    end_cue_idx: int
    start_ms: int
    end_ms: int
    scale: float
    offset_ms: float
    confidence: float
    cue_count: int
    label: str = ""


@dataclass
class AlignmentResult:
    mode: str
    summary: str
    scale: float
    offset_ms: float
    fps_label: str
    confidence: float
    speech_overlap_f1: float
    segments: list[AlignmentSegmentReport] = field(default_factory=list)
    anchors: list[AnchorPoint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    applied: bool = True


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def build_subtitle_activity_curve(
    cues: Sequence[SubtitleCue],
    duration_ms: int,
    rate_hz: int = VAD_RATE_HZ,
    use_original: bool = True,
) -> np.ndarray:
    """Convert subtitle cue intervals into a smooth [0, 1] activity curve at rate_hz."""
    max_cue_end = max(((c.orig_end_ms if use_original else c.end_ms) for c in cues), default=0)
    total_ms = max(duration_ms, max_cue_end, 1000)
    n_frames = int(np.ceil(total_ms * rate_hz / 1000.0)) + 4
    curve = np.zeros(n_frames, dtype=np.float32)

    ms_per_frame = 1000.0 / rate_hz
    ramp = 3  # 60ms soft edge

    for cue in cues:
        s = cue.orig_start_ms if use_original else cue.start_ms
        e = cue.orig_end_ms if use_original else cue.end_ms
        if e <= s:
            continue
        i0 = max(0, int(round(s / ms_per_frame)))
        i1 = min(n_frames, int(round(e / ms_per_frame)))
        if i1 <= i0:
            i1 = min(n_frames, i0 + 1)
        curve[i0:i1] = 1.0
        # Soft ramp on outer 60ms edges for smoother gradient matching
        for r in range(1, ramp + 1):
            w = (ramp + 1 - r) / (ramp + 1) * 0.45
            if i0 - r >= 0 and curve[i0 - r] < w:
                curve[i0 - r] = w
            if i1 - 1 + r < n_frames and curve[i1 - 1 + r] < w:
                curve[i1 - 1 + r] = w

    return curve


def build_intervals_activity_curve(
    intervals_ms: Sequence[tuple[int, int]],
    duration_ms: int,
    rate_hz: int = VAD_RATE_HZ,
) -> np.ndarray:
    max_end = max((e for _, e in intervals_ms), default=0)
    total_ms = max(duration_ms, max_end, 1000)
    n_frames = int(np.ceil(total_ms * rate_hz / 1000.0)) + 4
    curve = np.zeros(n_frames, dtype=np.float32)
    ms_per_frame = 1000.0 / rate_hz
    for s, e in intervals_ms:
        if e <= s:
            continue
        i0 = max(0, int(round(s / ms_per_frame)))
        i1 = min(n_frames, int(round(e / ms_per_frame)))
        curve[i0:i1] = 1.0
    return curve


def _warp_curve(curve: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6 or curve.size == 0:
        return curve
    n_out = max(1, int(round(curve.size * scale)))
    x_out = np.arange(n_out, dtype=np.float64) / scale
    x_in = np.arange(curve.size, dtype=np.float64)
    return np.interp(x_out, x_in, curve, left=0.0, right=0.0).astype(np.float32)


def _fft_xcorr_lags(
    sub_curve: np.ndarray,
    target_curve: np.ndarray,
    max_lag_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bias-free cross-correlation for lags in [-max_lag, +max_lag].

    Positive lag `d` means target occurs later: t_target = t_sub + d * dt.
    Returns (lags, snr_scores).
    """
    ns = sub_curve.size
    nt = target_curve.size
    if ns < 5 or nt < 5:
        return np.array([0], dtype=np.int32), np.array([0.0], dtype=np.float32)

    s = sub_curve.astype(np.float64)
    t = target_curve.astype(np.float64)
    s_zm = s - s.mean()
    t_zm = t - t.mean()

    s_norm = float(np.sqrt(np.sum(s_zm * s_zm)))
    t_norm = float(np.sqrt(np.sum(t_zm * t_zm)))
    if s_norm < 1e-6 or t_norm < 1e-6:
        return np.array([0], dtype=np.int32), np.array([0.0], dtype=np.float32)

    n_fft = _next_pow2(ns + nt)
    ft = np.fft.rfft(t_zm, n=n_fft)
    fs = np.fft.rfft(s_zm, n=n_fft)
    cc = np.fft.irfft(ft * np.conj(fs), n=n_fft)

    max_pos = min(max_lag_frames, nt - max(10, ns // 5))
    max_neg = min(max_lag_frames, ns - max(10, ns // 5))
    max_pos = max(1, max_pos)
    max_neg = max(1, max_neg)

    neg_lags = np.arange(-max_neg, 0, dtype=np.int32)
    pos_lags = np.arange(0, max_pos + 1, dtype=np.int32)
    neg_vals = cc[n_fft - max_neg : n_fft]
    pos_vals = cc[0 : max_pos + 1]

    lags = np.concatenate((neg_lags, pos_lags))
    raw_vals = np.concatenate((neg_vals, pos_vals))

    # Normalize by overlap-adjusted geometric energy so edge lags don't distort SNR
    ncc = raw_vals / (s_norm * t_norm + 1e-9)
    med = float(np.median(ncc))
    mad = float(np.median(np.abs(ncc - med))) * 1.4826
    std = max(mad, float(np.std(ncc)) * 0.25, 1e-6)
    snr = ((ncc - med) / std).astype(np.float32)
    return lags, snr


def _parabolic_refine(scores: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= scores.size - 1:
        return float(idx)
    y0, y1, y2 = float(scores[idx - 1]), float(scores[idx]), float(scores[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    return float(idx) + max(-0.5, min(0.5, delta))


def _top_peaks(lags: np.ndarray, scores: np.ndarray, k: int = 3, min_sep_frames: int = 100) -> list[tuple[float, float]]:
    if scores.size == 0:
        return [(0.0, 0.0)]
    order = np.argsort(scores)[::-1]
    chosen: list[tuple[float, float]] = []
    for idx in order:
        lag_val = float(lags[idx])
        if any(abs(lag_val - prev_lag) < min_sep_frames for prev_lag, _ in chosen):
            continue
        refined_idx = _parabolic_refine(scores, int(idx))
        refined_lag = float(lags[0]) + refined_idx
        chosen.append((refined_lag, float(scores[idx])))
        if len(chosen) >= k:
            break
    return chosen or [(0.0, 0.0)]


def _match_fps_label(scale: float) -> tuple[str, float]:
    for label, preset in FPS_PRESETS:
        if abs(scale - preset) <= 0.00018:
            return label, preset
    return f"自訂倍速 ({scale:.6f}x)", scale


def _evaluate_overlap_f1(
    cues: Sequence[SubtitleCue],
    target_curve: np.ndarray,
    rate_hz: int = VAD_RATE_HZ,
) -> float:
    if not cues or target_curve.size == 0:
        return 0.0
    aligned_curve = build_subtitle_activity_curve(
        cues, duration_ms=int(target_curve.size * 1000 / rate_hz), rate_hz=rate_hz, use_original=False
    )
    n = min(aligned_curve.size, target_curve.size)
    a = (aligned_curve[:n] > 0.5).astype(np.float32)
    b = (target_curve[:n] > 0.35).astype(np.float32)
    inter = float(np.sum(a * b))
    denom = float(np.sum(a) + np.sum(b))
    if denom < 1e-6:
        return 0.0
    return (2.0 * inter / denom) * 100.0


def _windowed_local_offsets(
    sub_cues: Sequence[SubtitleCue],
    target_curve: np.ndarray,
    init_scale: float,
    init_offset_ms: float,
    rate_hz: int = VAD_RATE_HZ,
    search_radius_ms: int = 45_000,
) -> list[tuple[float, float, float]]:
    """Measure local offset delta (relative to init_scale*t + init_offset) in dialogue windows.

    Returns list of (window_center_orig_ms, delta_ms, snr).
    """
    if not sub_cues:
        return []
    t_min = min(c.orig_start_ms for c in sub_cues)
    t_max = max(c.orig_end_ms for c in sub_cues)
    span = max(1, t_max - t_min)

    n_windows = min(14, max(4, int(round(span / 240_000))))
    win_len = max(60_000.0, span / n_windows * 1.35)
    step = span / n_windows

    ms_per_frame = 1000.0 / rate_hz
    t_zm = (target_curve - target_curve.mean()).astype(np.float64)
    results: list[tuple[float, float, float]] = []

    for w_idx in range(n_windows):
        w_start = t_min + w_idx * step - win_len * 0.15
        w_end = w_start + win_len
        w_cues = [c for c in sub_cues if c.orig_end_ms >= w_start and c.orig_start_ms <= w_end]
        if len(w_cues) < 3:
            continue
        active_dur = sum(c.orig_duration_ms for c in w_cues)
        if active_dur < 3000:
            continue

        local_s0 = min(c.orig_start_ms for c in w_cues)
        local_e0 = max(c.orig_end_ms for c in w_cues)
        # Build local warped template starting at 0
        local_dur = max(2000, int(round((local_e0 - local_s0) * init_scale)))
        n_tmpl = int(np.ceil(local_dur / ms_per_frame)) + 4
        tmpl = np.zeros(n_tmpl, dtype=np.float64)
        for c in w_cues:
            i0 = max(0, int(round((c.orig_start_ms - local_s0) * init_scale / ms_per_frame)))
            i1 = min(n_tmpl, int(round((c.orig_end_ms - local_s0) * init_scale / ms_per_frame)))
            if i1 > i0:
                tmpl[i0:i1] = 1.0
        tmpl -= tmpl.mean()
        t_norm = float(np.sqrt(np.sum(tmpl * tmpl)))
        if t_norm < 1e-6:
            continue

        expected_start_ms = init_scale * local_s0 + init_offset_ms
        center_frame = int(round(expected_start_ms / ms_per_frame))
        rad_frames = int(round(search_radius_ms / ms_per_frame))

        slice_start = max(0, center_frame - rad_frames)
        slice_end = min(target_curve.size, center_frame + rad_frames + n_tmpl)
        if slice_end - slice_start <= n_tmpl + 4:
            continue

        tgt_slice = t_zm[slice_start:slice_end]
        n_fft = _next_pow2(tgt_slice.size + n_tmpl)
        cc = np.fft.irfft(
            np.fft.rfft(tgt_slice, n=n_fft) * np.conj(np.fft.rfft(tmpl, n=n_fft)),
            n=n_fft,
        )
        valid_len = tgt_slice.size - n_tmpl + 1
        scores = cc[:valid_len]
        med = float(np.median(scores))
        mad = float(np.median(np.abs(scores - med))) * 1.4826
        std = max(mad, float(np.std(scores)) * 0.25, 1e-6)
        snr_arr = (scores - med) / std

        best_idx = int(np.argmax(snr_arr))
        best_snr = float(snr_arr[best_idx])
        refined_idx = _parabolic_refine(snr_arr.astype(np.float32), best_idx)
        matched_frame = slice_start + refined_idx
        delta_ms = (matched_frame - center_frame) * ms_per_frame
        w_center_orig = 0.5 * (local_s0 + local_e0)
        results.append((w_center_orig, float(delta_ms), best_snr))

    return results


def _ransac_line(points: Sequence[tuple[float, float, float]], tol_ms: float = 350.0) -> tuple[float, float, list[int]]:
    """Fit delta(t) = slope * t + intercept robustly across (t_ms, delta_ms, weight)."""
    if not points:
        return 0.0, 0.0, []
    if len(points) == 1:
        return 0.0, points[0][1], [0]

    best_score = -1.0
    best_inliers: list[int] = []
    n = len(points)

    # Test horizontal (slope=0) candidates first + all pairs
    candidates: list[tuple[float, float]] = [(0.0, p[1]) for p in points]
    for i in range(n):
        for j in range(i + 1, n):
            dx = points[j][0] - points[i][0]
            if abs(dx) < 30_000:
                continue
            slope = (points[j][1] - points[i][1]) / dx
            if abs(slope) > 0.08:
                continue
            intercept = points[i][1] - slope * points[i][0]
            candidates.append((slope, intercept))

    for slope, intercept in candidates:
        inliers: list[int] = []
        w_sum = 0.0
        for idx, (x, y, w) in enumerate(points):
            if abs((slope * x + intercept) - y) <= tol_ms:
                inliers.append(idx)
                w_sum += max(0.5, w)
        if w_sum > best_score:
            best_score = w_sum
            best_inliers = inliers

    if len(best_inliers) < 2:
        med_y = float(np.median([p[1] for p in points]))
        return 0.0, med_y, best_inliers

    xs = np.array([points[i][0] for i in best_inliers], dtype=np.float64)
    ys = np.array([points[i][1] for i in best_inliers], dtype=np.float64)
    ws = np.array([max(0.5, points[i][2]) for i in best_inliers], dtype=np.float64)
    mx = float(np.average(xs, weights=ws))
    my = float(np.average(ys, weights=ws))
    denom = float(np.sum(ws * (xs - mx) ** 2))
    if denom < 1e-3:
        return 0.0, my, best_inliers
    slope = float(np.sum(ws * (xs - mx) * (ys - my)) / denom)
    intercept = my - slope * mx
    return slope, intercept, best_inliers


def _group_dialogue_blocks(
    cues: Sequence[SubtitleCue],
    gap_threshold_ms: int = 1800,
    min_block_cues: int = 4,
    max_block_span_ms: int = 65_000,
) -> list[list[SubtitleCue]]:
    if not cues:
        return []
    blocks: list[list[SubtitleCue]] = [[cues[0]]]
    for cue in cues[1:]:
        cur = blocks[-1]
        gap = cue.orig_start_ms - cur[-1].orig_end_ms
        span = cue.orig_end_ms - cur[0].orig_start_ms
        if (gap >= gap_threshold_ms and len(cur) >= min_block_cues) or span >= max_block_span_ms:
            blocks.append([cue])
        else:
            cur.append(cue)

    # Merge tiny trailing block into previous
    if len(blocks) >= 2 and len(blocks[-1]) < 3:
        blocks[-2].extend(blocks[-1])
        blocks.pop()
    return blocks


def _solve_piecewise_cuts(
    all_cues: Sequence[SubtitleCue],
    dial_cues: Sequence[SubtitleCue],
    target_curve: np.ndarray,
    base_scale: float,
    candidate_offsets_ms: Sequence[float],
    rate_hz: int = VAD_RATE_HZ,
) -> list[SyncSegment]:
    blocks = _group_dialogue_blocks(dial_cues)
    if len(blocks) <= 1:
        return []

    ms_per_frame = 1000.0 / rate_hz
    t_zm = (target_curve - target_curve.mean()).astype(np.float32)

    # Cluster nearby candidate offsets (within 250ms) and expand with fine neighborhood
    raw_cands = sorted(set(float(round(o)) for o in candidate_offsets_ms))
    clustered: list[float] = []
    for o in raw_cands:
        if not clustered or abs(o - clustered[-1]) > 250.0:
            clustered.append(o)

    if not clustered:
        clustered = [0.0]

    cand_arr = np.array(clustered, dtype=np.float64)
    n_blocks = len(blocks)
    n_cands = len(clustered)

    # Score matrix [block, cand]
    scores = np.zeros((n_blocks, n_cands), dtype=np.float64)
    block_gaps_sec = np.zeros(n_blocks, dtype=np.float64)

    for b_idx, blk in enumerate(blocks):
        if b_idx > 0:
            gap_ms = max(0, blk[0].orig_start_ms - blocks[b_idx - 1][-1].orig_end_ms)
            block_gaps_sec[b_idx] = gap_ms / 1000.0

        # Active frame offsets inside block relative to base_scale
        blk_frames: list[int] = []
        for c in blk:
            f0 = int(round(c.orig_start_ms * base_scale / ms_per_frame))
            f1 = max(f0 + 1, int(round(c.orig_end_ms * base_scale / ms_per_frame)))
            blk_frames.extend(range(f0, f1))
        if not blk_frames:
            continue
        f_arr = np.array(blk_frames, dtype=np.int64)

        for c_idx, off_ms in enumerate(clustered):
            shift_f = int(round(off_ms / ms_per_frame))
            shifted = f_arr + shift_f
            valid = shifted[(shifted >= 0) & (shifted < t_zm.size)]
            if valid.size == 0:
                scores[b_idx, c_idx] = -1.0
            else:
                # Reward active speech overlap normalized by block size
                scores[b_idx, c_idx] = float(np.sum(t_zm[valid])) / max(1, f_arr.size)

    # Viterbi DP across blocks with scene-gap-aware jump penalty
    dp = np.zeros((n_blocks, n_cands), dtype=np.float64)
    back = np.zeros((n_blocks, n_cands), dtype=np.int32)
    dp[0] = scores[0]

    for b_idx in range(1, n_blocks):
        gap_s = block_gaps_sec[b_idx]
        # Higher penalty when gap between blocks is short (discourages mid-scene jumps)
        jump_penalty = 0.24 + 0.55 * float(np.exp(-gap_s / 2.5))
        for c_idx in range(n_cands):
            best_val = -1e18
            best_prev = 0
            for p_idx in range(n_cands):
                pen = 0.0 if abs(cand_arr[c_idx] - cand_arr[p_idx]) <= 150.0 else jump_penalty
                val = dp[b_idx - 1, p_idx] - pen + scores[b_idx, c_idx]
                if val > best_val:
                    best_val = val
                    best_prev = p_idx
            dp[b_idx, c_idx] = best_val
            back[b_idx, c_idx] = best_prev

    chosen_idx = [0] * n_blocks
    chosen_idx[-1] = int(np.argmax(dp[-1]))
    for b_idx in range(n_blocks - 2, -1, -1):
        chosen_idx[b_idx] = int(back[b_idx + 1, chosen_idx[b_idx + 1]])

    chosen_offsets = [clustered[i] for i in chosen_idx]

    # Group consecutive blocks sharing similar offset into segments mapped onto all_cues indices
    merged_blocks: list[tuple[int, int, float]] = []  # (first_orig_ms, last_orig_ms, approx_offset)
    cur_start = blocks[0][0].orig_start_ms
    cur_end = blocks[0][-1].orig_end_ms
    cur_off = chosen_offsets[0]
    for b_idx in range(1, n_blocks):
        if abs(chosen_offsets[b_idx] - cur_off) <= 300.0:
            cur_end = blocks[b_idx][-1].orig_end_ms
        else:
            merged_blocks.append((cur_start, cur_end, cur_off))
            cur_start = blocks[b_idx][0].orig_start_ms
            cur_end = blocks[b_idx][-1].orig_end_ms
            cur_off = chosen_offsets[b_idx]
    merged_blocks.append((cur_start, cur_end, cur_off))

    # Map segment time spans cleanly onto all_cues indices
    segments: list[SyncSegment] = []
    cue_idx_cursor = 0
    n_all = len(all_cues)

    for seg_i, (s_ms, e_ms, approx_off) in enumerate(merged_blocks):
        start_cue_idx = cue_idx_cursor
        if seg_i == len(merged_blocks) - 1:
            end_cue_idx = n_all
        else:
            next_s_ms = merged_blocks[seg_i + 1][0]
            split_ms = 0.5 * (e_ms + next_s_ms)
            end_cue_idx = start_cue_idx
            while end_cue_idx < n_all and all_cues[end_cue_idx].orig_start_ms < split_ms:
                end_cue_idx += 1
        cue_idx_cursor = end_cue_idx
        if end_cue_idx <= start_cue_idx:
            continue

        # Refine each segment's exact offset via ±2.5s high-res local correlation
        seg_dial = [c for c in dial_cues if s_ms <= c.orig_start_ms <= e_ms]
        refined_off, seg_snr = _refine_segment_offset(
            seg_dial or all_cues[start_cue_idx:end_cue_idx],
            target_curve,
            base_scale,
            approx_off,
            search_radius_ms=2500,
            rate_hz=rate_hz,
        )
        conf = min(99.5, max(25.0, seg_snr * 12.0))
        segments.append(
            SyncSegment(
                start_cue_idx=start_cue_idx,
                end_cue_idx=end_cue_idx,
                scale=base_scale,
                offset_ms=refined_off,
                confidence=conf,
                label=f"片段 {len(segments) + 1}",
            )
        )

    return segments


def _refine_segment_offset(
    cues: Sequence[SubtitleCue],
    target_curve: np.ndarray,
    scale: float,
    approx_offset_ms: float,
    search_radius_ms: int = 2500,
    rate_hz: int = VAD_RATE_HZ,
) -> tuple[float, float]:
    if not cues or target_curve.size == 0:
        return approx_offset_ms, 0.0
    ms_per_frame = 1000.0 / rate_hz
    s0 = min(c.orig_start_ms for c in cues)
    e0 = max(c.orig_end_ms for c in cues)
    dur_scaled = max(1000, int(round((e0 - s0) * scale)))
    n_tmpl = int(np.ceil(dur_scaled / ms_per_frame)) + 4
    tmpl = np.zeros(n_tmpl, dtype=np.float64)
    for c in cues:
        i0 = max(0, int(round((c.orig_start_ms - s0) * scale / ms_per_frame)))
        i1 = min(n_tmpl, int(round((c.orig_end_ms - s0) * scale / ms_per_frame)))
        if i1 > i0:
            tmpl[i0:i1] = 1.0
    tmpl -= tmpl.mean()
    if np.sum(tmpl * tmpl) < 1e-6:
        return approx_offset_ms, 0.0

    t_zm = (target_curve - target_curve.mean()).astype(np.float64)
    center_f = int(round((s0 * scale + approx_offset_ms) / ms_per_frame))
    rad_f = int(round(search_radius_ms / ms_per_frame))

    sl0 = max(0, center_f - rad_f)
    sl1 = min(t_zm.size, center_f + rad_f + n_tmpl)
    if sl1 - sl0 <= n_tmpl + 2:
        return approx_offset_ms, 0.0

    tgt_slice = t_zm[sl0:sl1]
    n_fft = _next_pow2(tgt_slice.size + n_tmpl)
    cc = np.fft.irfft(
        np.fft.rfft(tgt_slice, n=n_fft) * np.conj(np.fft.rfft(tmpl, n=n_fft)),
        n=n_fft,
    )[: tgt_slice.size - n_tmpl + 1]

    med = float(np.median(cc))
    mad = float(np.median(np.abs(cc - med))) * 1.4826
    std = max(mad, float(np.std(cc)) * 0.25, 1e-6)
    snr_arr = ((cc - med) / std).astype(np.float32)

    best_idx = int(np.argmax(snr_arr))
    best_snr = float(snr_arr[best_idx])
    ref_idx = _parabolic_refine(snr_arr, best_idx)
    matched_f = sl0 + ref_idx
    delta_ms = (matched_f - center_f) * ms_per_frame
    return approx_offset_ms + float(delta_ms), best_snr


def align_document_to_signal(
    doc: SubtitleDocument,
    target_curve: np.ndarray,
    duration_ms: int,
    mode_name: str = "audio_vad",
    detect_fps: bool = True,
    detect_cuts: bool = True,
    max_shift_sec: float = 600.0,
    rate_hz: int = VAD_RATE_HZ,
    apply_result: bool = True,
) -> AlignmentResult:
    """Align subtitle document against a 50Hz speech/reference activity curve."""
    if not doc.cues:
        return AlignmentResult(
            mode=mode_name,
            summary="字幕檔案沒有可用的對話行。",
            scale=1.0,
            offset_ms=0.0,
            fps_label="1:1 原速",
            confidence=0.0,
            speech_overlap_f1=0.0,
            warnings=["未偵測到任何字幕行"],
            applied=False,
        )

    dial_cues = doc.dialogue_cues()
    sub_curve = build_subtitle_activity_curve(dial_cues, duration_ms=duration_ms, rate_hz=rate_hz, use_original=True)
    ms_per_frame = 1000.0 / rate_hz
    max_lag_frames = int(round(max(max_shift_sec, 0.45 * max(duration_ms, doc.orig_duration_ms()) / 1000.0) * rate_hz))

    ratios = [r for _, r in FPS_PRESETS] if detect_fps else [1.0]
    best_cand = (1.0, 0.0, -1e9)
    all_global_peaks: list[tuple[float, float, float]] = []

    for scale in ratios:
        warped = _warp_curve(sub_curve, scale)
        lags, snrs = _fft_xcorr_lags(warped, target_curve, max_lag_frames=max_lag_frames)
        peaks = _top_peaks(lags, snrs, k=3, min_sep_frames=100)
        for lag_f, snr in peaks:
            # Slight tie-break bonus toward 1.0x so short clips don't pick a random FPS ratio falsely
            adj_snr = snr + (0.6 if abs(scale - 1.0) < 1e-6 else 0.0)
            off_ms = lag_f * ms_per_frame
            all_global_peaks.append((scale, off_ms, snr))
            if adj_snr > best_cand[2]:
                best_cand = (scale, off_ms, adj_snr)

    cand_scale, cand_offset_ms, cand_snr = best_cand

    # Windowed check across timeline for fine slope refinement & cut detection
    win_pts = _windowed_local_offsets(
        dial_cues,
        target_curve,
        init_scale=cand_scale,
        init_offset_ms=cand_offset_ms,
        rate_hz=rate_hz,
        search_radius_ms=120_000 if detect_cuts else 60_000,
    )

    good_pts = [p for p in win_pts if p[2] >= 3.0]
    if len(good_pts) < 2:
        good_pts = win_pts

    final_scale = cand_scale
    final_offset = cand_offset_ms
    segments: list[SyncSegment] = []
    warnings: list[str] = []

    if len(good_pts) >= 3:
        d_slope, d_intercept, inliers = _ransac_line(good_pts, tol_ms=350.0)
        refined_scale = cand_scale * (1.0 + d_slope)
        if detect_fps and abs(d_slope) > 0.00018 and len(inliers) >= max(3, int(len(good_pts) * 0.55)):
            fps_label, snapped_scale = _match_fps_label(refined_scale)
            # Snap to named FPS preset if close, else keep refined slope
            use_scale = snapped_scale if abs(refined_scale - snapped_scale) < 0.00025 else refined_scale
            # Re-measure global offset at refined scale
            warped_ref = _warp_curve(sub_curve, use_scale)
            lags, snrs = _fft_xcorr_lags(warped_ref, target_curve, max_lag_frames=max_lag_frames)
            top_lag, top_snr = _top_peaks(lags, snrs, k=1)[0]
            final_scale = use_scale
            final_offset = top_lag * ms_per_frame
            win_pts = _windowed_local_offsets(
                dial_cues, target_curve, init_scale=final_scale, init_offset_ms=final_offset, rate_hz=rate_hz
            )
            good_pts = [p for p in win_pts if p[2] >= 3.0] or win_pts
        else:
            # Fine refine offset using inlier median delta
            if inliers:
                med_delta = float(np.median([good_pts[i][1] for i in inliers]))
                if abs(med_delta) <= 800.0:
                    final_offset += med_delta

    # Snap scale very close to 1.0 back to exact 1.0
    if abs(final_scale - 1.0) <= 0.00015:
        final_scale = 1.0

    # Check if piecewise cuts exist across windows
    max_win_dev = max((abs(p[1]) for p in good_pts), default=0.0)
    needs_cuts = detect_cuts and len(good_pts) >= 4 and (max_win_dev > 550.0 or cand_snr < 5.5)

    if needs_cuts:
        cand_offs = [final_offset]
        cand_offs.extend(final_offset + p[1] for p in win_pts)
        # Also include top global peaks at final_scale
        for sc, off, _ in all_global_peaks:
            if abs(sc - final_scale) < 0.001:
                cand_offs.append(off)
        solved_segs = _solve_piecewise_cuts(
            doc.cues, dial_cues, target_curve, final_scale, cand_offs, rate_hz=rate_hz
        )
        # Only adopt multi-segment if there are genuine distinct jumps (> 450ms) and >=2 segments
        if len(solved_segs) >= 2:
            distinct = any(
                abs(solved_segs[i].offset_ms - solved_segs[i - 1].offset_ms) > 450.0
                for i in range(1, len(solved_segs))
            )
            if distinct:
                segments = solved_segs

    if not segments:
        # Refine single affine offset at full resolution
        final_offset, refined_snr = _refine_segment_offset(
            dial_cues, target_curve, final_scale, final_offset, search_radius_ms=2000, rate_hz=rate_hz
        )
        cand_snr = max(cand_snr, refined_snr)
        segments = [
            SyncSegment(
                start_cue_idx=0,
                end_cue_idx=len(doc.cues),
                scale=final_scale,
                offset_ms=final_offset,
                confidence=min(99.5, max(20.0, cand_snr * 10.5)),
                label="全片單一區段",
            )
        ]

    if apply_result:
        apply_segments(doc, segments)

    # Evaluate post-alignment overlap F1
    f1 = _evaluate_overlap_f1(dial_cues if apply_result else doc.cues, target_curve, rate_hz=rate_hz)
    fps_label, _ = _match_fps_label(final_scale)

    # Confidence combines XCorr SNR and F1 speech overlap
    snr_score = min(100.0, max(0.0, (cand_snr - 2.0) * 11.0))
    conf = round(min(99.8, max(10.0, 0.55 * snr_score + 0.45 * min(100.0, f1 * 1.25))), 1)

    seg_reports: list[AlignmentSegmentReport] = []
    for seg in segments:
        sub_slice = doc.cues[seg.start_cue_idx : seg.end_cue_idx]
        if not sub_slice:
            continue
        seg_reports.append(
            AlignmentSegmentReport(
                start_cue_idx=seg.start_cue_idx,
                end_cue_idx=seg.end_cue_idx,
                start_ms=sub_slice[0].start_ms,
                end_ms=sub_slice[-1].end_ms,
                scale=seg.scale,
                offset_ms=round(seg.offset_ms, 1),
                confidence=round(seg.confidence, 1),
                cue_count=len(sub_slice),
                label=seg.label,
            )
        )

    if len(seg_reports) > 1:
        summary = f"偵測到 {len(seg_reports)} 個剪輯分段並完成分段對齊（{fps_label}）"
    elif abs(final_scale - 1.0) > 0.0002:
        summary = f"偵測到速度漂移 {fps_label}，起始偏移 {final_offset:+.0f} ms"
    else:
        summary = f"已校正固定偏移 {final_offset:+.0f} ms"

    if conf < 55.0:
        warnings.append("自動偵測信心度偏低（可能含有大量配樂或剪輯差異），建議試聽前後段並用錨點微調。")

    return AlignmentResult(
        mode=mode_name,
        summary=summary,
        scale=final_scale,
        offset_ms=round(final_offset, 1),
        fps_label=fps_label,
        confidence=conf,
        speech_overlap_f1=round(f1, 1),
        segments=seg_reports,
        warnings=warnings,
        applied=apply_result,
    )


def _extract_tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def align_document_to_reference_subtitle(
    doc: SubtitleDocument,
    ref_doc: SubtitleDocument,
    detect_fps: bool = True,
    detect_cuts: bool = True,
    apply_result: bool = True,
) -> AlignmentResult:
    """Align target Chinese subtitle against an in-sync reference subtitle track."""
    ref_dial = ref_doc.dialogue_cues()
    duration_ms = max(ref_doc.orig_duration_ms(), doc.orig_duration_ms(), 1000)
    ref_curve = build_subtitle_activity_curve(ref_dial, duration_ms=duration_ms, rate_hz=VAD_RATE_HZ, use_original=True)

    res = align_document_to_signal(
        doc,
        ref_curve,
        duration_ms=duration_ms,
        mode_name="reference_subtitle",
        detect_fps=detect_fps,
        detect_cuts=detect_cuts,
        apply_result=apply_result,
    )

    if not apply_result or not doc.cues or not ref_dial:
        return res

    # Cue-boundary snap & text-anchor polish per segment
    anchors: list[AnchorPoint] = []
    ref_tokens = [_extract_tokens(c.text) for c in ref_dial]

    for seg in res.segments:
        seg_cues = doc.cues[seg.start_cue_idx : seg.end_cue_idx]
        residuals: list[float] = []
        text_residuals: list[float] = []

        r_ptr = 0
        for cue in seg_cues:
            if not cue.is_dialogue:
                continue
            while r_ptr < len(ref_dial) and ref_dial[r_ptr].orig_end_ms < cue.start_ms - 800:
                r_ptr += 1

            best_r = None
            best_ov = 0
            scan = r_ptr
            while scan < len(ref_dial) and ref_dial[scan].orig_start_ms <= cue.end_ms + 800:
                rc = ref_dial[scan]
                ov = min(cue.end_ms, rc.orig_end_ms) - max(cue.start_ms, rc.orig_start_ms)
                if ov > best_ov:
                    best_ov = ov
                    best_r = (scan, rc)
                scan += 1

            if best_r is not None and best_ov > 150:
                r_idx, rc = best_r
                dur_ratio = cue.duration_ms / max(1, rc.orig_duration_ms)
                if 0.45 <= dur_ratio <= 2.2:
                    diff_start = rc.orig_start_ms - cue.start_ms
                    if abs(diff_start) <= 600:
                        residuals.append(float(diff_start))
                    # Check Latin/CJK token match (bilingual subs or same-language subs!)
                    ctok = _extract_tokens(cue.text)
                    rtok = ref_tokens[r_idx]
                    if ctok and rtok:
                        inter = len(ctok & rtok)
                        if inter >= 2 or (inter / max(1, min(len(ctok), len(rtok))) >= 0.45):
                            text_residuals.append(float(diff_start))
                            if len(anchors) < 12:
                                anchors.append(
                                    AnchorPoint(
                                        orig_ms=cue.orig_start_ms,
                                        target_ms=rc.orig_start_ms,
                                        cue_index=cue.index,
                                        label=f"語意錨點 #{cue.index}",
                                    )
                                )

        chosen_res = text_residuals if len(text_residuals) >= 5 else residuals
        if len(chosen_res) >= 5:
            med_shift = float(np.median(chosen_res))
            if abs(med_shift) >= 15.0:
                for c in seg_cues:
                    c.start_ms = max(0, int(round(c.start_ms + med_shift)))
                    c.end_ms = max(c.start_ms + 50, int(round(c.end_ms + med_shift)))
                seg.offset_ms = round(seg.offset_ms + med_shift, 1)

    if len(res.segments) == 1:
        res.offset_ms = res.segments[0].offset_ms
        res.summary = f"參考字幕對齊完成（偏移 {res.offset_ms:+.0f} ms，{res.fps_label}）"
    else:
        res.summary = f"參考字幕分段對齊完成（{len(res.segments)} 個區段，{res.fps_label}）"
    res.anchors = anchors
    return res


def align_document_with_whisper_segments(
    doc: SubtitleDocument,
    whisper_segments: Sequence[tuple[int, int, str]],
    duration_ms: int,
    detect_fps: bool = True,
    detect_cuts: bool = True,
    apply_result: bool = True,
) -> AlignmentResult:
    """Align subtitle document using Whisper speech intervals + optional text anchor matching."""
    intervals = [(s, e) for s, e, _ in whisper_segments if e > s]
    speech_curve = build_intervals_activity_curve(intervals, duration_ms=duration_ms, rate_hz=VAD_RATE_HZ)

    res = align_document_to_signal(
        doc,
        speech_curve,
        duration_ms=duration_ms,
        mode_name="whisper_ai",
        detect_fps=detect_fps,
        detect_cuts=detect_cuts,
        apply_result=apply_result,
    )

    if not apply_result or not whisper_segments:
        return res

    # Text-anchor polish (matches Mandarin/Chinese audio or bilingual English lines!)
    w_tokens = [(_extract_tokens(txt), s, e) for s, e, txt in whisper_segments if txt.strip()]
    anchors: list[AnchorPoint] = []
    for seg in res.segments:
        seg_cues = doc.cues[seg.start_cue_idx : seg.end_cue_idx]
        diffs: list[float] = []
        for cue in seg_cues:
            if not cue.is_dialogue:
                continue
            ctok = _extract_tokens(cue.text)
            if len(ctok) < 2:
                continue
            for wtok, ws, we in w_tokens:
                if we < cue.start_ms - 800 or ws > cue.end_ms + 800:
                    continue
                inter = len(ctok & wtok)
                if inter >= 2 and inter / max(1, min(len(ctok), len(wtok))) >= 0.45:
                    diff = ws - cue.start_ms
                    if abs(diff) <= 650:
                        diffs.append(float(diff))
                        if len(anchors) < 12:
                            anchors.append(
                                AnchorPoint(
                                    orig_ms=cue.orig_start_ms,
                                    target_ms=ws,
                                    cue_index=cue.index,
                                    label=f"AI 語意錨點 #{cue.index}",
                                )
                            )
                        break
        if len(diffs) >= 4:
            med_shift = float(np.median(diffs))
            if abs(med_shift) >= 15.0:
                for c in seg_cues:
                    c.start_ms = max(0, int(round(c.start_ms + med_shift)))
                    c.end_ms = max(c.start_ms + 50, int(round(c.end_ms + med_shift)))
                seg.offset_ms = round(seg.offset_ms + med_shift, 1)

    if len(res.segments) == 1:
        res.offset_ms = res.segments[0].offset_ms
        res.summary = f"Whisper AI 語音對齊完成（偏移 {res.offset_ms:+.0f} ms，{res.fps_label}）"
    else:
        res.summary = f"Whisper AI 分段對齊完成（{len(res.segments)} 個區段，{res.fps_label}）"
    res.anchors = anchors
    return res
