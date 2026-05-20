from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .blocks import Block


def _audio_lpf(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return audio.astype(np.float32)
    sos = sps.butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    return sps.sosfiltfilt(sos, audio).astype(np.float32)


def _deemphasis(audio: np.ndarray, sr: int, tau_s: float) -> np.ndarray:
    """First-order de-emphasis H(s) = 1/(1+sτ) — inverse of pre-emphasis.
    Cuts HF so the triangular FM-demod noise lies below the voice spectrum."""
    b_z, a_z = sps.bilinear([1.0], [tau_s, 1.0], fs=sr)
    return sps.lfilter(b_z, a_z, audio).astype(np.float32)


class FMDemodulator(Block):
    """Quadrature FM demodulator. Complex IQ -> recovered audio in [-1, 1].
    Optional de-emphasis (τ µs) and envelope squelch mimic a real NBFM receiver."""

    name = "FM Demodulator"

    def __init__(
        self,
        freq_deviation_hz: float = 2500.0,
        audio_lpf_hz: float = 3400.0,
        deemphasis_us: float = 0.0,
        squelch_threshold: float = 0.0,
    ):
        self.freq_deviation_hz = float(freq_deviation_hz)
        self.audio_lpf_hz = float(audio_lpf_hz)
        self.deemphasis_us = float(deemphasis_us)
        self.squelch_threshold = float(squelch_threshold)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        # Instantaneous phase difference between consecutive samples,
        # naturally wrapped to [-pi, pi] by np.angle.
        phase_diff = np.angle(x[1:] * np.conj(x[:-1]))
        audio_raw = phase_diff * sr / (2.0 * np.pi * self.freq_deviation_hz)
        audio_raw = np.concatenate(([0.0], audio_raw)).astype(np.float32)
        mask = None
        if self.squelch_threshold > 0:
            mask = self._noise_squelch_mask(audio_raw, sr)
        audio = audio_raw
        if self.deemphasis_us > 0:
            audio = _deemphasis(audio, sr, self.deemphasis_us * 1e-6)
        audio = _audio_lpf(audio, sr, self.audio_lpf_hz)
        if mask is not None:
            audio = (audio * mask).astype(np.float32)
        return audio

    def _noise_squelch_mask(self, audio_raw: np.ndarray, sr: int) -> np.ndarray:
        """Noise-detect squelch: measure RMS of the demod output above the voice
        band (where speech has almost no energy but FM triangular noise does).
        Low HF noise = clean signal = squelch open."""
        nyq = 0.5 * sr
        low = min(max(self.audio_lpf_hz + 600.0, 4000.0), nyq * 0.6)
        high = min(low * 2.0, nyq * 0.95)
        if high <= low:
            return np.ones_like(audio_raw, dtype=np.float32)
        sos = sps.butter(4, [low, high], btype="band", fs=sr, output="sos")
        hf = sps.sosfiltfilt(sos, audio_raw).astype(np.float32)
        win = max(1, int(0.03 * sr))
        ker = np.ones(win, dtype=np.float32) / win
        hf_rms = np.sqrt(np.convolve(hf * hf, ker, mode="same") + 1e-12)
        mask = (hf_rms < self.squelch_threshold).astype(np.float32)
        ramp = max(1, win // 2)
        ramp_ker = np.ones(ramp, dtype=np.float32) / ramp
        return np.convolve(mask, ramp_ker, mode="same").astype(np.float32)


class AMDemodulator(Block):
    """Envelope detector for AM. Removes DC and applies optional audio LPF."""

    name = "AM Demodulator"

    def __init__(self, modulation_index: float = 0.7, audio_lpf_hz: float = 3400.0):
        self.modulation_index = float(modulation_index)
        self.audio_lpf_hz = float(audio_lpf_hz)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        envelope = np.abs(x).astype(np.float32)
        audio = (envelope - float(np.mean(envelope))) / max(self.modulation_index, 1e-6)
        return _audio_lpf(audio, sr, self.audio_lpf_hz)


class SSBDemodulator(Block):
    """Coherent SSB demod at baseband: take real part (after conjugating LSB)."""

    name = "SSB Demodulator"

    def __init__(self, sideband: str = "USB", audio_lpf_hz: float = 3400.0):
        sb = sideband.upper()
        if sb not in ("USB", "LSB"):
            raise ValueError(f"sideband must be 'USB' or 'LSB', got {sideband!r}")
        self.sideband = sb
        self.audio_lpf_hz = float(audio_lpf_hz)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        if self.sideband == "LSB":
            x = np.conj(x)
        audio = np.real(x).astype(np.float32)
        return _audio_lpf(audio, sr, self.audio_lpf_hz)
