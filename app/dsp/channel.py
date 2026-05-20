from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import butter, sosfiltfilt

from .blocks import Block


@dataclass(frozen=True)
class Tap:
    delay_s: float
    amplitude_db: float


@dataclass(frozen=True)
class MultipathProfile:
    taps: List[Tap]
    # Residual Doppler from moving scatterers in the environment (Hz) — applied
    # even when TX/RX are stationary (passing vehicles, swaying foliage,
    # ionospheric drift). Combined RMS with mobility Doppler at runtime.
    scatterer_doppler_hz: float = 0.0
    # Rician K-factor (dB) for the dominant (first) tap when Doppler > 0.
    # +inf: pure LOS (no fading on tap 0). -inf: fully diffuse (Rayleigh).
    k_factor_db: float = float("inf")
    extra_attenuation_db: float = 0.0
    description: str = ""


@dataclass(frozen=True)
class Band:
    name: str
    carrier_default_hz: float
    carrier_range_hz: Tuple[float, float]
    scenarios: Dict[str, MultipathProfile]
    description: str = ""


# Profiles loosely follow COST-207 / ITU-R reference models, adapted to
# narrow-band voice radio. `scatterer_doppler_hz` is the residual Doppler from
# *environmental* motion (passing vehicles, foliage, ionospheric drift) — it
# applies even for stationary TX/RX. Mobility Doppler is added at runtime
# from the user-selected speed, as RMS sum.
BANDS: Dict[str, Band] = {
    "HF (3–30 MHz)": Band(
        name="HF",
        carrier_default_hz=14e6,
        carrier_range_hz=(3e6, 30e6),
        description="Short-wave: ground wave at short range, ionospheric skywave at DX.",
        scenarios={
            "Ground wave (LOS)": MultipathProfile(
                taps=[Tap(0.0, 0.0)],
                scatterer_doppler_hz=0.0,
                k_factor_db=float("inf"),
                description="Direct ground wave over short distance, no skywave.",
            ),
            "Ionospheric (single hop)": MultipathProfile(
                taps=[Tap(0.0, 0.0), Tap(2.0e-3, -3.0)],
                scatterer_doppler_hz=0.5,
                k_factor_db=3.0,
                description="Ground wave plus 1-hop ionospheric bounce (~2 ms delay).",
            ),
            "Ionospheric (multi-hop)": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(2.0e-3, -3.0),
                    Tap(4.5e-3, -6.0),
                ],
                scatterer_doppler_hz=1.0,
                k_factor_db=float("-inf"),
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
                scatterer_doppler_hz=0.2,
                k_factor_db=15.0,
                description="Strong LOS with weak ground bounce.",
            ),
            "Urban": MultipathProfile(
                taps=[
                    Tap(0.0, -3.0),
                    Tap(0.5e-6, 0.0),
                    Tap(1.5e-6, -3.0),
                    Tap(3.0e-6, -8.0),
                ],
                scatterer_doppler_hz=3.0,
                k_factor_db=2.0,
                description="Building reflections, narrow streets, 1–3 µs spread.",
            ),
            "Hilly / mountainous": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.2e-6, -2.0),
                    Tap(10e-6, -6.0),
                    Tap(18e-6, -12.0),
                ],
                scatterer_doppler_hz=0.5,
                k_factor_db=6.0,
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
                scatterer_doppler_hz=0.2,
                k_factor_db=12.0,
                description="Strong LOS, weak ground/vegetation scatter.",
            ),
            "Suburban": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.3e-6, -5.0),
                    Tap(1.0e-6, -10.0),
                ],
                scatterer_doppler_hz=2.0,
                k_factor_db=6.0,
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
                scatterer_doppler_hz=5.0,
                k_factor_db=float("-inf"),
                description="COST-207 TU-like: building reflections, 1–3 µs spread.",
            ),
            "Dense forest": MultipathProfile(
                taps=[
                    Tap(0.0, 0.0),
                    Tap(0.1e-6, -4.0),
                    Tap(0.3e-6, -8.0),
                ],
                scatterer_doppler_hz=3.0,
                k_factor_db=0.0,
                extra_attenuation_db=10.0,
                description="Heavy foliage absorption (+10 dB) and weak scatter.",
            ),
        },
    ),
}


SPEED_OF_LIGHT_M_S = 299_792_458.0


def mobility_doppler_hz(velocity_kmh: float, carrier_hz: float) -> float:
    """Classical Doppler fd = v/c · fc for a moving platform at velocity v (km/h)."""
    return abs(velocity_kmh) / 3.6 * carrier_hz / SPEED_OF_LIGHT_M_S


class MultipathChannel(Block):
    """Narrowband-equivalent multipath with fractional delays (FFT) and
    optional Rayleigh/Rician time-varying fading (Doppler-shaped complex
    Gaussian process per tap).

    When Doppler == 0 the channel collapses to a static deterministic-phase
    model (sum of tap complex gains, fractional delay). When Doppler > 0 the
    *strongest* tap (by amplitude, not by index) carries the Rician LOS with
    K-factor k_factor_db; all other taps are unit-variance Rayleigh.
    """

    name = "Multipath Channel"

    def __init__(
        self,
        band_name: str,
        scenario_name: str,
        virtual_carrier_hz: float,
        velocity_kmh: float = 0.0,
        seed: Optional[int] = None,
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
        self.velocity_kmh = float(velocity_kmh)
        fd_mob = mobility_doppler_hz(self.velocity_kmh, self.virtual_carrier_hz)
        self.fd_effective = float(
            np.sqrt(fd_mob ** 2 + self.profile.scatterer_doppler_hz ** 2)
        )
        self.rng = np.random.default_rng(seed)

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        if len(x) == 0:
            return x
        complex_input = np.iscomplexobj(x)
        work = x.astype(np.complex64, copy=False) if complex_input else x.astype(np.complex64)
        n = len(work)

        max_delay_s = max(tap.delay_s for tap in self.profile.taps)
        pad = int(np.ceil(max_delay_s * sr)) + 2
        N = next_fast_len(n + pad)
        X = fft(work, N)
        freqs = np.fft.fftfreq(N, d=1.0 / sr)

        fc = self.virtual_carrier_hz
        fd = self.fd_effective
        K_db = self.profile.k_factor_db
        dominant_i = max(
            range(len(self.profile.taps)),
            key=lambda j: self.profile.taps[j].amplitude_db,
        )

        out = np.zeros(n, dtype=np.complex64)
        for i, tap in enumerate(self.profile.taps):
            amp = 10.0 ** (tap.amplitude_db / 20.0)
            H = np.exp(-1j * 2.0 * np.pi * freqs * tap.delay_s)
            delayed = ifft(X * H)[:n].astype(np.complex64)
            los_phase = np.exp(-1j * 2.0 * np.pi * fc * tap.delay_s)

            if fd <= 0.0:
                gain_t: np.ndarray = np.complex64(los_phase)
            else:
                diffuse = self._diffuse_process(n, sr, fd)
                if i == dominant_i:
                    if np.isposinf(K_db):
                        gain_t = np.complex64(los_phase)
                    elif np.isneginf(K_db):
                        gain_t = diffuse
                    else:
                        K = 10.0 ** (K_db / 10.0)
                        a = np.sqrt(K / (K + 1.0))
                        b = np.sqrt(1.0 / (K + 1.0))
                        gain_t = (a * los_phase + b * diffuse).astype(np.complex64)
                else:
                    gain_t = diffuse

            out += (amp * gain_t * delayed).astype(np.complex64)

        if self.profile.extra_attenuation_db > 0.0:
            out *= 10.0 ** (-self.profile.extra_attenuation_db / 20.0)

        return out if complex_input else np.real(out).astype(x.dtype)

    def _diffuse_process(self, n: int, sr: int, fd: float) -> np.ndarray:
        """Unit-variance complex-Gaussian process band-limited to ±fd Hz.
        Generated at a low rate (~20·fd) to stay numerically stable for very
        slow Doppler, then linearly interpolated to audio sr."""
        fade_rate = max(20.0 * fd, 10.0)
        fade_n = int(np.ceil(n * fade_rate / sr)) + 8
        re = self.rng.standard_normal(fade_n)
        im = self.rng.standard_normal(fade_n)
        raw = (re + 1j * im) / np.sqrt(2.0)

        nyq = 0.5 * fade_rate
        cutoff = min(max(fd / nyq, 0.01), 0.99)
        sos = butter(4, cutoff, btype="low", output="sos")
        filt_re = sosfiltfilt(sos, raw.real)
        filt_im = sosfiltfilt(sos, raw.imag)
        filt = filt_re + 1j * filt_im
        std = float(np.std(filt)) or 1.0
        filt = filt / std

        t_fade = np.arange(fade_n) / fade_rate
        t_target = np.arange(n) / sr
        up_re = np.interp(t_target, t_fade, filt.real)
        up_im = np.interp(t_target, t_fade, filt.imag)
        return (up_re + 1j * up_im).astype(np.complex64)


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
