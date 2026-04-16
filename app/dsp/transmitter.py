from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .blocks import Block


class FMModulator(Block):
    """Baseband FM modulator. Audio in [-1, 1] -> complex IQ on unit circle."""

    name = "FM Modulator"

    def __init__(self, freq_deviation_hz: float = 2500.0):
        self.freq_deviation_hz = float(freq_deviation_hz)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        # Phase = 2*pi * f_dev * integral(audio) / sr
        phase = 2.0 * np.pi * self.freq_deviation_hz / sr * np.cumsum(x)
        return np.exp(1j * phase).astype(np.complex64)


class AMModulator(Block):
    """Baseband AM modulator. Audio in [-1, 1] -> complex envelope (1 + m*x)."""

    name = "AM Modulator"

    def __init__(self, modulation_index: float = 0.7):
        self.modulation_index = float(modulation_index)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        envelope = 1.0 + self.modulation_index * x
        return envelope.astype(np.complex64)


class SSBModulator(Block):
    """Baseband SSB modulator. Analytic signal (USB) or its conjugate (LSB)."""

    name = "SSB Modulator"

    def __init__(self, sideband: str = "USB"):
        sb = sideband.upper()
        if sb not in ("USB", "LSB"):
            raise ValueError(f"sideband must be 'USB' or 'LSB', got {sideband!r}")
        self.sideband = sb

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        analytic = sps.hilbert(x).astype(np.complex64)
        if self.sideband == "LSB":
            analytic = np.conj(analytic)
        return analytic
