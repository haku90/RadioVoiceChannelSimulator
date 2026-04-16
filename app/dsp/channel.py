from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .blocks import Block


@dataclass(frozen=True)
class Tap:
    delay_s: float
    amplitude_db: float


@dataclass(frozen=True)
class MultipathProfile:
    taps: List[Tap]
    extra_attenuation_db: float = 0.0
    description: str = ""


@dataclass(frozen=True)
class Band:
    name: str
    carrier_default_hz: float
    carrier_range_hz: Tuple[float, float]
    scenarios: Dict[str, MultipathProfile]
    description: str = ""


# Profiles loosely follow COST-207 / ITU-R reference models,
# adapted to narrow-band voice radio and organised by frequency band.
BANDS: Dict[str, Band] = {
    "HF (3–30 MHz)": Band(
        name="HF",
        carrier_default_hz=14e6,
        carrier_range_hz=(3e6, 30e6),
        description="Short-wave: ground wave at short range, ionospheric skywave at DX.",
        scenarios={
            "Ground wave (LOS)": MultipathProfile(
                taps=[Tap(0.0, 0.0)],
                description="Direct ground wave over short distance, no skywave.",
            ),
            "Ionospheric (single hop)": MultipathProfile(
                taps=[Tap(0.0, 0.0), Tap(2.0e-3, -3.0)],
                description="Ground wave plus 1-hop ionospheric bounce (~2 ms delay).",
            ),
            "Ionospheric (multi-hop)": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(2.0e-3, -3.0),
                    Tap(4.5e-3, -6.0),
                ],
                description="Ground + 1-hop + 2-hop, strong variability (nighttime DX).",
            ),
        },
    ),
    "VHF (30–300 MHz)": Band(
        name="VHF",
        carrier_default_hz=150e6,
        carrier_range_hz=(30e6, 300e6),
        description="Line-of-sight plus diffraction; marine, aviation, 2m amateur.",
        scenarios={
            "Open terrain (LOS)": MultipathProfile(
                taps=[Tap(0.0, 0.0), Tap(0.3e-6, -15.0)],
                description="Strong LOS with weak ground bounce.",
            ),
            "Urban": MultipathProfile(
                taps=[
                    Tap(0.0, -3.0),
                    Tap(0.5e-6, 0.0),
                    Tap(1.5e-6, -3.0),
                    Tap(3.0e-6, -8.0),
                ],
                description="Building reflections, narrow streets, 1–3 µs spread.",
            ),
            "Hilly / mountainous": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.2e-6, -2.0),
                    Tap(10e-6, -6.0),
                    Tap(18e-6, -12.0),
                ],
                description="Distant hillside reflections, up to ~20 µs delay spread.",
            ),
        },
    ),
    "UHF (300 MHz–3 GHz)": Band(
        name="UHF",
        carrier_default_hz=446e6,
        carrier_range_hz=(300e6, 3000e6),
        description="Predominantly LOS, dense short-delay multipath; PMR, 70cm, cellular.",
        scenarios={
            "Open terrain (LOS)": MultipathProfile(
                taps=[Tap(0.0, 0.0), Tap(0.2e-6, -12.0)],
                description="Strong LOS, weak ground/vegetation scatter.",
            ),
            "Suburban": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.3e-6, -5.0),
                    Tap(1.0e-6, -10.0),
                ],
                description="Mixed residential, moderate scattering.",
            ),
            "Urban dense": MultipathProfile(
                taps=[
                    Tap(0.0, -3.0),
                    Tap(0.2e-6, 0.0),
                    Tap(0.5e-6, -2.0),
                    Tap(1.6e-6, -6.0),
                    Tap(2.3e-6, -8.0),
                ],
                description="COST-207 TU-like: building reflections, 1–3 µs spread.",
            ),
            "Dense forest": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.1e-6, -4.0),
                    Tap(0.3e-6, -8.0),
                ],
                extra_attenuation_db=10.0,
                description="Heavy foliage absorption (+10 dB) and weak scatter.",
            ),
        },
    ),
}


class MultipathChannel(Block):
    """Narrowband-equivalent multipath: each tap = complex gain (carrier-phase
    dependent) plus optional integer-sample delay."""

    name = "Multipath Channel"

    def __init__(
        self,
        band_name: str,
        scenario_name: str,
        virtual_carrier_hz: float,
    ):
        if band_name not in BANDS:
            raise ValueError(f"Unknown band: {band_name!r}")
        band = BANDS[band_name]
        if scenario_name not in band.scenarios:
            raise ValueError(
                f"Scenario {scenario_name!r} not valid for band {band_name!r}"
            )
        self.profile = band.scenarios[scenario_name]
        self.virtual_carrier_hz = float(virtual_carrier_hz)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        complex_input = np.iscomplexobj(x)
        work = x.astype(np.complex64) if not complex_input else x
        out = np.zeros_like(work)

        fc = self.virtual_carrier_hz
        for tap in self.profile.taps:
            amp = 10.0 ** (tap.amplitude_db / 20.0)
            phase = -2.0 * np.pi * fc * tap.delay_s
            gain = amp * np.exp(1j * phase)
            delay_samples = int(round(tap.delay_s * sr))
            if delay_samples == 0:
                out += (gain * work).astype(out.dtype)
            elif delay_samples < len(work):
                out[delay_samples:] += (gain * work[:len(work) - delay_samples]).astype(out.dtype)

        if self.profile.extra_attenuation_db > 0.0:
            out *= 10.0 ** (-self.profile.extra_attenuation_db / 20.0)

        return out if complex_input else np.real(out).astype(x.dtype)


class AWGNChannel(Block):
    """Additive white Gaussian noise at a target SNR (dB) relative to input power."""

    name = "AWGN Channel"

    def __init__(self, snr_db: float, seed: Optional[int] = None):
        self.snr_db = float(snr_db)
        self.rng = np.random.default_rng(seed)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        signal_power = float(np.mean(np.abs(x) ** 2))
        if signal_power <= 0.0:
            return x
        noise_power = signal_power / (10.0 ** (self.snr_db / 10.0))
        n = len(x)
        if np.iscomplexobj(x):
            noise = (
                self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)
            ) * np.sqrt(noise_power / 2.0)
        else:
            noise = self.rng.standard_normal(n) * np.sqrt(noise_power)
        return (x + noise).astype(x.dtype)
