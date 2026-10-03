from __future__ import annotations

import numpy as np


def signal_rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


def _ls_gain(clean: np.ndarray, recovered: np.ndarray) -> float:
    n = min(len(clean), len(recovered))
    c = clean[:n].astype(np.float64)
    r = recovered[:n].astype(np.float64)
    denom = float(np.dot(c, c)) + 1e-12
    return float(np.dot(r, c)) / denom


def measure_signal_gain_db(clean: np.ndarray, recovered: np.ndarray) -> float:
    """Gain applied to the signal component only (noise-independent).

    Fits recovered ≈ gain · clean by least squares, so uncorrelated noise
    does not inflate the number. Negative = attenuation, positive =
    amplification (e.g. constructive multipath in AM/SSB)."""
    gain = _ls_gain(clean, recovered)
    return 20.0 * np.log10(abs(gain) + 1e-20)


def measure_output_snr(clean: np.ndarray, recovered: np.ndarray) -> float:
    """Estimate output SNR by fitting recovered = gain * clean + noise (LS gain)."""
    n = min(len(clean), len(recovered))
    c = clean[:n].astype(np.float64)
    r = recovered[:n].astype(np.float64)
    gain = _ls_gain(clean, recovered)
    estimated = gain * c
    noise = r - estimated
    sp = float(np.mean(estimated ** 2)) + 1e-20
    np_ = float(np.mean(noise ** 2)) + 1e-20
    return 10.0 * np.log10(sp / np_)


def stoi_score(clean: np.ndarray, degraded: np.ndarray, sr: int) -> float:
    """Short-Time Objective Intelligibility (Taal et al. 2011) in [0, 1].

    Both signals are truncated to the common length; the DSP chain is zero-lag
    (zero-phase filtering), so no alignment is needed. STOI resamples to 10 kHz
    internally, so only the 0-5 kHz band matters (which is where voice lives).
    """
    from pystoi import stoi

    n = min(len(clean), len(degraded))
    if n < sr // 2:  # STOI needs at least ~0.5 s of signal
        return float("nan")
    return float(stoi(clean[:n], degraded[:n], sr, extended=False))
