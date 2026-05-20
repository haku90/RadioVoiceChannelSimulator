from __future__ import annotations

import numpy as np
from scipy import signal as sps

from .blocks import Block


def _preemphasis(x: np.ndarray, sr: int, tau_s: float) -> np.ndarray:
    """First-order pre-emphasis H(s) = (1+sτ)/(1+s·τ/50). The second pole caps
    the HF boost at ~34 dB to avoid runaway gain at Nyquist."""
    tau_p = tau_s / 50.0
    b_z, a_z = sps.bilinear([tau_s, 1.0], [tau_p, 1.0], fs=sr)
    return sps.lfilter(b_z, a_z, x).astype(np.float32)


class FMModulator(Block):
    """Baseband FM modulator. Audio in [-1, 1] -> complex IQ on unit circle.
    Optional pre-emphasis (τ in µs) boosts HF before frequency modulation."""

    name = "FM Modulator"

    def __init__(self, freq_deviation_hz: float = 2500.0, preemphasis_us: float = 0.0):
        self.freq_deviation_hz = float(freq_deviation_hz)
        self.preemphasis_us = float(preemphasis_us)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.preemphasis_us > 0:
            x = _preemphasis(x, sr, self.preemphasis_us * 1e-6)
            # Hard-clip peaks to keep within [-1, 1] so peak deviation stays bounded.
            x = np.clip(x, -1.0, 1.0)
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
