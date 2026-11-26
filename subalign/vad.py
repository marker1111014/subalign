from __future__ import annotations

from dataclasses import dataclass
import numpy as np


SAMPLE_RATE = 16000
FRAME_HOP = 320       # 20 ms -> 50 Hz speech curve
FRAME_WIN = 400       # 25 ms Hann window
N_FFT = 512
PEAK_HOP = 160        # 10 ms -> 100 Hz waveform peaks
VAD_RATE_HZ = 50
PEAK_RATE_HZ = 100

_HANN = np.hanning(FRAME_WIN).astype(np.float32)
_FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLE_RATE)
_LOW_SLICE = slice(2, 8)        # ~62 - 219 Hz
_SPEECH_SLICE = slice(8, 110)   # ~250 - 3406 Hz
_HIGH_SLICE = slice(135, 250)   # ~4219 - 7812 Hz


@dataclass
class AudioAnalysis:
    duration_ms: int
    vad_rate_hz: int
    speech_prob: np.ndarray       # float32 [0..1] at 50 Hz
    peak_rate_hz: int
    waveform_min: np.ndarray      # int8 [-127..127] at 100 Hz
    waveform_max: np.ndarray      # int8 [-127..127] at 100 Hz


def _moving_avg(arr: np.ndarray, radius: int) -> np.ndarray:
    if len(arr) == 0 or radius <= 0:
        return arr
    k = 2 * radius + 1
    padded = np.pad(arr, (radius, radius), mode="edge")
    csum = np.empty(len(padded) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    return ((csum[k:] - csum[:-k]) / k).astype(np.float32)


def _fast_noise_floor(log_energy: np.ndarray, block_frames: int = 25, window_blocks: int = 7) -> np.ndarray:
    """Estimate a 3.5-second adaptive background floor in O(N) time."""
    n = len(log_energy)
    if n < block_frames:
        return np.full_like(log_energy, float(np.percentile(log_energy, 15)) if n else 0.0)

    n_blocks = int(np.ceil(n / block_frames))
    pad_len = n_blocks * block_frames - n
    padded = np.pad(log_energy, (0, pad_len), mode="edge").reshape(n_blocks, block_frames)
    # 20th percentile per 0.5s block
    block_q20 = np.percentile(padded, 20, axis=1)

    half = window_blocks // 2
    b_pad = np.pad(block_q20, (half, half), mode="edge")
    # Sliding 2nd-minimum across 3.5s of blocks avoids isolated silence spikes while rejecting steady BGM
    floors = np.empty(n_blocks, dtype=np.float32)
    for idx in range(n_blocks):
        win = np.partition(b_pad[idx : idx + window_blocks], 1)
        floors[idx] = float(win[1])

    # Interpolate block centers smoothly back to frame rate
    block_centers = np.arange(n_blocks, dtype=np.float32) * block_frames + (block_frames * 0.5)
    frame_idx = np.arange(n, dtype=np.float32)
    return np.interp(frame_idx, block_centers, floors).astype(np.float32)


class StreamingVadAnalyzer:
    """Computes streaming 50Hz speech-band VAD features and 100Hz waveform peaks in low RAM."""

    def __init__(self) -> None:
        self._sample_buf = np.empty(0, dtype=np.float32)
        self._peak_buf = np.empty(0, dtype=np.float32)
        self._total_samples = 0

        self._log_speech: list[np.ndarray] = []
        self._band_ratio: list[np.ndarray] = []
        self._tonality: list[np.ndarray] = []

        self._wf_min: list[np.ndarray] = []
        self._wf_max: list[np.ndarray] = []

    def feed(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        if samples.dtype == np.int16:
            f32 = samples.astype(np.float32) * (1.0 / 32768.0)
        else:
            f32 = np.asarray(samples, dtype=np.float32)
        if f32.ndim > 1:
            f32 = f32.mean(axis=0)

        self._total_samples += f32.size

        # 1. Waveform peaks @ 100 Hz
        p_in = np.concatenate((self._peak_buf, f32)) if self._peak_buf.size else f32
        n_peaks = p_in.size // PEAK_HOP
        if n_peaks > 0:
            usable = p_in[: n_peaks * PEAK_HOP].reshape(n_peaks, PEAK_HOP)
            mins = np.clip(np.round(usable.min(axis=1) * 127.0), -127, 127).astype(np.int8)
            maxs = np.clip(np.round(usable.max(axis=1) * 127.0), -127, 127).astype(np.int8)
            self._wf_min.append(mins)
            self._wf_max.append(maxs)
            self._peak_buf = p_in[n_peaks * PEAK_HOP :]
        else:
            self._peak_buf = p_in

        # 2. Spectral speech features @ 50 Hz
        s_in = np.concatenate((self._sample_buf, f32)) if self._sample_buf.size else f32
        if s_in.size < FRAME_WIN:
            self._sample_buf = s_in
            return

        n_frames = 1 + (s_in.size - FRAME_WIN) // FRAME_HOP
        strides = (s_in.strides[0] * FRAME_HOP, s_in.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            s_in, shape=(n_frames, FRAME_WIN), strides=strides
        )
        windowed = frames * _HANN
        spec = np.fft.rfft(windowed, n=N_FFT, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)

        e_low = power[:, _LOW_SLICE].sum(axis=1)
        p_speech = power[:, _SPEECH_SLICE]
        e_speech = p_speech.sum(axis=1)
        e_high = power[:, _HIGH_SLICE].sum(axis=1)

        log_sp = np.log1p(e_speech * 0.1)
        ratio = e_speech / (e_low + e_speech + e_high + 1e-8)

        # Wiener entropy (spectral flatness) in speech formant band
        log_mean = np.log(p_speech + 1e-10).mean(axis=1)
        arith_mean = np.maximum(p_speech.mean(axis=1), 1e-10)
        flatness = np.exp(log_mean) / arith_mean
        tonal = np.clip(1.0 - flatness, 0.0, 1.0)

        self._log_speech.append(log_sp)
        self._band_ratio.append(ratio.astype(np.float32))
        self._tonality.append(tonal.astype(np.float32))

        consumed = n_frames * FRAME_HOP
        self._sample_buf = s_in[consumed:].copy()

    def finalize(self) -> AudioAnalysis:
        duration_ms = int(round((self._total_samples / SAMPLE_RATE) * 1000.0))

        wf_min = np.concatenate(self._wf_min) if self._wf_min else np.zeros(0, dtype=np.int8)
        wf_max = np.concatenate(self._wf_max) if self._wf_max else np.zeros(0, dtype=np.int8)

        if not self._log_speech:
            return AudioAnalysis(
                duration_ms=duration_ms,
                vad_rate_hz=VAD_RATE_HZ,
                speech_prob=np.zeros(0, dtype=np.float32),
                peak_rate_hz=PEAK_RATE_HZ,
                waveform_min=wf_min,
                waveform_max=wf_max,
            )

        log_sp = np.concatenate(self._log_speech)
        ratio = np.concatenate(self._band_ratio)
        tonal = np.concatenate(self._tonality)

        floor = _fast_noise_floor(log_sp)
        snr = np.maximum(0.0, log_sp - floor)

        # Suppress sustained stationary tones (music chords / drones) via 0.8s modulation envelope
        slow = _moving_avg(snr, radius=20)
        mod = np.clip(np.abs(snr - slow) * 2.0, 0.0, 1.5)
        mod_weight = 0.55 + 0.45 * np.clip(mod, 0.0, 1.0)

        # Require minimum absolute signal energy so digital silence doesn't normalize to speech
        abs_gate = np.clip((log_sp - 0.04) * 5.0, 0.0, 1.0)
        raw = snr * (0.35 + 0.65 * ratio) * (0.30 + 0.70 * tonal) * mod_weight * abs_gate

        active = raw[raw > 1e-4]
        if active.size < 10:
            prob = np.zeros_like(raw, dtype=np.float32)
        else:
            p85 = float(np.percentile(active, 85))
            p20 = float(np.percentile(active, 20))
            scale = max(1e-4, p85 - p20 * 0.5)
            normed = np.clip((raw - p20 * 0.35) / scale, 0.0, 1.25)
            # Soft compression into [0, 1] and slight 100ms smoothing
            prob = np.tanh(normed * 1.15).astype(np.float32)
            prob = _moving_avg(prob, radius=2)
            prob = np.clip(prob, 0.0, 1.0)

        return AudioAnalysis(
            duration_ms=duration_ms,
            vad_rate_hz=VAD_RATE_HZ,
            speech_prob=prob,
            peak_rate_hz=PEAK_RATE_HZ,
            waveform_min=wf_min,
            waveform_max=wf_max,
        )


def analyze_audio_array(samples: np.ndarray) -> AudioAnalysis:
    analyzer = StreamingVadAnalyzer()
    chunk = SAMPLE_RATE * 10
    for i in range(0, samples.size, chunk):
        analyzer.feed(samples[i : i + chunk])
    return analyzer.finalize()
