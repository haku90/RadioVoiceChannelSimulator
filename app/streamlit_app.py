from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
from scipy import signal as sps

from app.dsp.channel import AWGNChannel, BANDS, MultipathChannel, mobility_doppler_hz
from app.dsp.metrics import measure_output_snr, measure_signal_gain_db, signal_rms, stoi_score
from app.dsp.pipeline import Pipeline
from app.dsp.receiver import AMDemodulator, FMDemodulator, SSBDemodulator
from app.dsp.source import load_wav
from app.dsp.transmitter import AMModulator, FMModulator, SSBModulator
from app.i18n import LANGUAGES, t

FAVICON_PATH = Path(__file__).parent / "assets" / "radio_waves.svg"

st.set_page_config(
    page_title="Radio Voice Channel Simulator",
    page_icon=str(FAVICON_PATH),
    layout="wide",
)

# Language selector — first thing in the sidebar
lang = st.sidebar.selectbox(
    t("language_label", "en"),
    list(LANGUAGES.keys()),
    index=0,
    format_func=lambda code: LANGUAGES[code],
    key="lang",
)

# Streamlit's built-in file uploader text is not translatable via API. Inject a tiny
# component that patches parent-document text nodes from inside an iframe. Same-origin,
# so window.parent.document is accessible.
if lang == "pl":
    components.html(
        """
        <script>
        (function () {
            const doc = window.parent.document;
            const map = [
                ["Drag and drop file here", "Przeciągnij i upuść plik tutaj"],
                ["Drag and drop files here", "Przeciągnij i upuść pliki tutaj"],
                ["Limit 200MB per file", "Limit 200 MB na plik"],
                ["Upload", "Wybierz plik"],
                ["Browse files", "Wybierz plik"],
            ];
            const walk = () => {
                const root = doc.querySelector('[data-testid="stFileUploader"]');
                if (!root) return;
                const w = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
                let n;
                while ((n = w.nextNode())) {
                    for (const [en, pl] of map) {
                        if (n.nodeValue.includes(en)) {
                            n.nodeValue = n.nodeValue.replace(en, pl);
                        }
                    }
                }
            };
            walk();
            const obs = new MutationObserver(walk);
            obs.observe(doc.body, { childList: true, subtree: true, characterData: true });
        })();
        </script>
        """,
        height=0,
    )

st.title(t("title", lang))

MODES = ("NFM", "WFM", "AM", "SSB-USB", "SSB-LSB")

NFM_DEFAULT_DEV_HZ = 2500
WFM_DEFAULT_DEV_HZ = 5000

with st.sidebar:
    st.header(t("parameters", lang))

    st.subheader(t("modulation", lang))
    mode = st.selectbox(t("mode", lang), MODES, index=0)
    if mode == "NFM":
        freq_dev = st.slider(
            t("nfm_deviation", lang),
            1500,
            3500,
            NFM_DEFAULT_DEV_HZ,
            step=100,
            help=t("nfm_deviation_help", lang),
        )
    elif mode == "WFM":
        freq_dev = st.slider(
            t("wfm_deviation", lang),
            3500,
            8000,
            WFM_DEFAULT_DEV_HZ,
            step=100,
            help=t("wfm_deviation_help", lang),
        )
    elif mode == "AM":
        am_index = st.slider(t("am_index", lang), 0.1, 1.0, 0.7, step=0.05)

    if mode in ("NFM", "WFM"):
        preemphasis_us = st.slider(
            t("preemphasis", lang),
            0, 1000, 750, step=50,
            help=t("preemphasis_help", lang),
        )
    else:
        preemphasis_us = 0

    st.subheader(t("channel", lang))
    band_name = st.selectbox(t("frequency_band", lang), list(BANDS.keys()), index=1)
    band = BANDS[band_name]
    st.caption(t(f"band_desc_{band_name}", lang))

    scenario_keys = list(band.scenarios.keys())
    scenario_name = st.selectbox(
        t("propagation_scenario", lang),
        scenario_keys,
        index=0,
        format_func=lambda key: t(f"scenario_{key}", lang),
    )
    st.caption(t(f"scenario_desc_{scenario_name}", lang))

    _profile = band.scenarios[scenario_name]

    fc_min_mhz = band.carrier_range_hz[0] / 1e6
    fc_max_mhz = band.carrier_range_hz[1] / 1e6
    fc_default_mhz = band.carrier_default_hz / 1e6
    virtual_carrier_mhz = st.number_input(
        t("virtual_carrier", lang),
        min_value=float(fc_min_mhz),
        max_value=float(fc_max_mhz),
        value=float(fc_default_mhz),
        step=0.1 if band.name == "HF" else 1.0,
        help=t("virtual_carrier_help", lang),
        key=f"fc_{band.name}",
    )

    MOBILITY_KMH = [0, 3, 30, 60, 120]
    velocity_kmh = st.select_slider(
        t("mobility", lang),
        options=MOBILITY_KMH,
        value=0,
        format_func=lambda v: t("mobility_stationary", lang) if v == 0 else f"{v} km/h",
        help=t("mobility_help", lang),
    )

    _fd_mob = mobility_doppler_hz(velocity_kmh, float(virtual_carrier_mhz) * 1e6)
    _fd_eff = float(np.sqrt(_fd_mob ** 2 + _profile.scatterer_doppler_hz ** 2))
    if np.isposinf(_profile.k_factor_db):
        _k_str = "∞ (LOS)"
    elif np.isneginf(_profile.k_factor_db):
        _k_str = "−∞ (Rayleigh)"
    else:
        _k_str = f"{_profile.k_factor_db:.0f} dB"
    if _fd_eff > 0:
        st.caption(
            f"fd = {_fd_eff:.2f} Hz "
            f"(mob {_fd_mob:.2f} + env {_profile.scatterer_doppler_hz:.2f}) · "
            f"K = {_k_str}"
        )
    else:
        st.caption(f"Static channel · K = {_k_str}")

    snr_db = st.slider(t("channel_snr", lang), -20, 40, 15)
    seed = st.number_input(t("rng_seed", lang), value=42, step=1)

    st.subheader(t("receiver", lang))
    audio_lpf = st.slider(t("audio_lpf", lang), 1000, 8000, 3400, step=100)
    if mode in ("NFM", "WFM"):
        deemphasis_us = st.slider(
            t("deemphasis", lang),
            0, 1000, 750, step=50,
            help=t("deemphasis_help", lang),
        )
        squelch = st.slider(
            t("squelch", lang),
            0.0, 1.5, 0.0, step=0.05,
            help=t("squelch_help", lang),
        )
    else:
        deemphasis_us = 0
        squelch = 0.0


# Mode-specific TX/RX parameters, so the sweep can build any mode with the sidebar values
_FM_DEV = {"NFM": NFM_DEFAULT_DEV_HZ, "WFM": WFM_DEFAULT_DEV_HZ}
if mode in _FM_DEV:
    _FM_DEV[mode] = freq_dev
_AM_INDEX = am_index if mode == "AM" else 0.7
_FM_PRE = float(preemphasis_us) if mode in ("NFM", "WFM") else 750.0
_FM_DE = float(deemphasis_us) if mode in ("NFM", "WFM") else 750.0
_FM_SQUELCH = float(squelch) if mode in ("NFM", "WFM") else 0.0


def build_pipeline(mode_sel: str = None, snr_sel: float = None) -> Pipeline:
    m = mode if mode_sel is None else mode_sel
    snr = snr_db if snr_sel is None else snr_sel
    if m in ("NFM", "WFM"):
        tx = FMModulator(freq_deviation_hz=_FM_DEV[m], preemphasis_us=_FM_PRE)
        rx = FMDemodulator(
            freq_deviation_hz=_FM_DEV[m],
            audio_lpf_hz=audio_lpf,
            deemphasis_us=_FM_DE,
            squelch_threshold=_FM_SQUELCH,
        )
    elif m == "AM":
        tx = AMModulator(modulation_index=_AM_INDEX)
        rx = AMDemodulator(modulation_index=_AM_INDEX, audio_lpf_hz=audio_lpf)
    elif m == "SSB-USB":
        tx = SSBModulator(sideband="USB")
        rx = SSBDemodulator(sideband="USB", audio_lpf_hz=audio_lpf)
    elif m == "SSB-LSB":
        tx = SSBModulator(sideband="LSB")
        rx = SSBDemodulator(sideband="LSB", audio_lpf_hz=audio_lpf)
    else:
        raise ValueError(f"Unknown mode {m}")
    return Pipeline(
        blocks=[
            tx,
            MultipathChannel(
                band_name=band_name,
                scenario_name=scenario_name,
                virtual_carrier_hz=float(virtual_carrier_mhz) * 1e6,
                velocity_kmh=float(velocity_kmh),
                seed=int(seed),
            ),
            AWGNChannel(snr_db=snr, seed=int(seed)),
            rx,
        ]
    )


SAMPLE_PATH = Path(__file__).parent / "assets" / "sample_pl.wav"

uploaded = st.file_uploader(t("upload_wav", lang), type=["wav"])
use_sample = st.checkbox(t("use_sample", lang), value=uploaded is None, key="use_sample")
if uploaded is None and not use_sample:
    st.info(t("upload_hint", lang))
    st.stop()

if uploaded is not None:
    source = uploaded
else:
    source = SAMPLE_PATH.read_bytes()
    st.caption(t("sample_caption", lang))

audio_in, sr = load_wav(io.BytesIO(source) if isinstance(source, bytes) else source)
duration = len(audio_in) / sr

audio_out = build_pipeline().run(audio_in, sr)
audio_out_safe = np.clip(audio_out, -1.0, 1.0)

rms_in = signal_rms(audio_in)
rms_out = signal_rms(audio_out)
signal_gain_db = measure_signal_gain_db(audio_in, audio_out)
total_level_db = 20.0 * np.log10(rms_out / rms_in) if rms_in > 0 else 0.0

stoi_val = stoi_score(audio_in, audio_out, sr)

c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
c1.metric(t("mode", lang), mode)
c2.metric(
    f"{band.name} / {t(f'scenario_{scenario_name}', lang)}",
    f"{virtual_carrier_mhz:.1f} MHz",
)
c3.metric(t("duration", lang), f"{duration:.2f} s")
c4.metric(t("input_rms", lang), f"{rms_in:.3f}")
c5.metric(t("output_rms", lang), f"{rms_out:.3f}")
c6.metric(
    t("signal_gain", lang),
    f"{signal_gain_db:+.1f} dB",
    help=t("signal_gain_help", lang, total=total_level_db),
)
c7.metric(t("output_snr", lang), f"{measure_output_snr(audio_in, audio_out):.1f} dB")
c8.metric(t("stoi", lang), "–" if np.isnan(stoi_val) else f"{stoi_val:.2f}", help=t("stoi_help", lang))

ca, cb = st.columns(2)
with ca:
    st.caption(t("input_caption", lang))
    st.audio(uploaded if uploaded is not None else source, format="audio/wav")
with cb:
    st.caption(t("output_caption", lang))
    out_buf = io.BytesIO()
    sf.write(out_buf, audio_out_safe, sr, format="WAV", subtype="PCM_16")
    out_bytes = out_buf.getvalue()
    st.audio(out_bytes, format="audio/wav")
    st.download_button(
        label=t("download_wav", lang),
        data=out_bytes,
        file_name=f"output_{mode}_{band.name}_{scenario_name.split(' ')[0]}_snr{snr_db}dB.wav",
        mime="audio/wav",
    )

DISPLAY_FMAX = max(4000.0, audio_lpf * 1.2)

tab_wave, tab_fft, tab_spec, tab_sweep = st.tabs(
    [t("tab_waveform", lang), t("tab_fft", lang), t("tab_spectrogram", lang), t("tab_sweep", lang)]
)

with tab_wave:
    normalize = st.checkbox(
        t("normalize_label", lang),
        value=False,
        help=t("normalize_help", lang),
    )
    t_in = np.arange(len(audio_in)) / sr
    t_out = np.arange(len(audio_out)) / sr
    y_in = audio_in
    y_out = audio_out
    if normalize:
        y_in = y_in / (np.max(np.abs(y_in)) or 1.0)
        y_out = y_out / (np.max(np.abs(y_out)) or 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_in, y=y_in, name=t("input_label", lang), line=dict(width=1)))
    fig.add_trace(go.Scatter(x=t_out, y=y_out, name=t("output_label", lang), line=dict(width=1)))
    fig.update_layout(
        xaxis_title=t("time_s", lang),
        yaxis_title=t("amplitude_normalised", lang) if normalize else t("amplitude", lang),
        height=400,
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, width="stretch")

with tab_fft:
    n_fft = int(2 ** np.ceil(np.log2(max(len(audio_in), len(audio_out)))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    spec_in = 20.0 * np.log10(np.abs(np.fft.rfft(audio_in, n=n_fft)) + 1e-12)
    spec_out = 20.0 * np.log10(np.abs(np.fft.rfft(audio_out, n=n_fft)) + 1e-12)
    mask = freqs <= DISPLAY_FMAX
    fig_fft = go.Figure()
    fig_fft.add_trace(
        go.Scatter(x=freqs[mask], y=spec_in[mask], name=t("input_label", lang), line=dict(width=1))
    )
    fig_fft.add_trace(
        go.Scatter(x=freqs[mask], y=spec_out[mask], name=t("output_label", lang), line=dict(width=1))
    )
    fig_fft.update_layout(
        xaxis_title=t("frequency_hz", lang),
        yaxis_title=t("magnitude_db", lang),
        height=400,
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig_fft, width="stretch")

with tab_spec:
    nperseg = min(1024, max(256, len(audio_out) // 200))
    f, t_spec, Sxx = sps.spectrogram(
        audio_out, fs=sr, nperseg=nperseg, noverlap=nperseg // 2
    )
    Sxx_db = 10.0 * np.log10(Sxx + 1e-12)
    mask = f <= DISPLAY_FMAX
    fig2 = go.Figure(
        go.Heatmap(
            x=t_spec,
            y=f[mask],
            z=Sxx_db[mask, :],
            colorscale="Viridis",
            colorbar=dict(title="dB"),
        )
    )
    fig2.update_layout(
        xaxis_title=t("time_s", lang),
        yaxis_title=t("frequency_hz", lang),
        height=400,
    )
    st.plotly_chart(fig2, width="stretch")

with tab_sweep:
    st.caption(t("sweep_intro", lang))
    sc1, sc2, sc3 = st.columns([2, 2, 1])
    sweep_modes = sc1.multiselect(
        t("sweep_modes", lang), MODES, default=[mode] + [m for m in ("NFM", "AM", "SSB-USB") if m != mode]
    )
    sweep_lo, sweep_hi = sc2.slider(t("sweep_range", lang), -20, 40, (-15, 30), step=5)
    sweep_step = sc3.selectbox(t("sweep_step", lang), [2.5, 5.0], index=1)

    if st.button(t("sweep_run", lang), type="primary") and sweep_modes:
        snr_grid = np.arange(sweep_lo, sweep_hi + 1e-9, sweep_step)
        n_runs = len(snr_grid) * len(sweep_modes)
        prog = st.progress(0.0, text=t("sweep_running", lang, n=n_runs))
        rows = []
        done = 0
        for m in sweep_modes:
            for s_db in snr_grid:
                y = build_pipeline(mode_sel=m, snr_sel=float(s_db)).run(audio_in, sr)
                rows.append((m, float(s_db), stoi_score(audio_in, y, sr), measure_output_snr(audio_in, y)))
                done += 1
                prog.progress(done / n_runs, text=t("sweep_running", lang, n=n_runs))
        prog.empty()

        fig_s = go.Figure()
        fig_o = go.Figure()
        for m in sweep_modes:
            pts = [r for r in rows if r[0] == m]
            label = m + (f" ({t('sweep_current', lang)})" if m == mode else "")
            fig_s.add_trace(go.Scatter(x=[r[1] for r in pts], y=[r[2] for r in pts], name=label, mode="lines+markers"))
            fig_o.add_trace(go.Scatter(x=[r[1] for r in pts], y=[r[3] for r in pts], name=label, mode="lines+markers"))
        fig_s.add_vline(x=snr_db, line_dash="dot", line_color="gray")
        fig_s.update_layout(xaxis_title=t("sweep_snr_axis", lang), yaxis_title=t("sweep_stoi_axis", lang),
                            yaxis=dict(range=[0, 1]), height=400, legend=dict(orientation="h"))
        fig_o.update_layout(xaxis_title=t("sweep_snr_axis", lang), yaxis_title=t("sweep_out_snr_axis", lang),
                            height=400, legend=dict(orientation="h"))
        st.plotly_chart(fig_s, width="stretch")
        st.plotly_chart(fig_o, width="stretch")
        st.caption(t("sweep_note", lang))
