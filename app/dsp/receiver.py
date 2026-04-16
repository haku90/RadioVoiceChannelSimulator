from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .blocks import Block


def _audio_lpf(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if cutoff_hz <= 0 or cutoff_hz >= sr / 2:
        return audio.astype(np.float32)
    sos = sps.butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    return sps.sosfiltfilt(sos, audio).astype(np.float32)


class FMDemodulator(Block):
    """Quadrature FM demodulator. Complex IQ -> recovered audio in [-1, 1]."""

    name = "FM Demodulator"

    def __init__(self, freq_deviation_hz: float = 2500.0, audio_lpf_hz: float = 3400.0):
        self.freq_deviation_hz = float(freq_deviation_hz)
        self.audio_lpf_hz = float(audio_lpf_hz)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        # Instantaneous phase difference between consecutive samples,
        # naturally wrapped to [-pi, pi] by np.angle.
        phase_diff = np.angle(x[1:] * np.conj(x[:-1]))
        audio = phase_diff * sr / (2.0 * np.pi * self.freq_deviation_hz)
        audio = np.concatenate(([0.0], audio)).astype(np.float32)
        return _audio_lpf(audio, sr, self.audio_lpf_hz)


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
