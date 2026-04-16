# Radio Voice Channel Simulator

A simulator for analysing voice transmission over a radio channel: source → transmitter → channel → receiver. Phase 0 implements a baseband FM modulator, AWGN channel and FM demodulator with a Streamlit UI for interactive experiments.

## Quick start

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
streamlit run app/streamlit_app.py
```

Streamlit opens a browser tab. Upload a mono WAV, then adjust the sidebar parameters:

- **FM frequency deviation** — modulation depth on the transmitter side
- **Channel SNR** — additive white Gaussian noise level
- **Audio LPF cutoff** — post-demodulation low-pass filter

The page shows input and output players, waveform overlay, output spectrogram, and an estimated output SNR.

## Project layout

```
app/
  dsp/
    blocks.py        # Block ABC
    source.py        # WAV loader (mono, normalised)
    transmitter.py   # FM modulator (baseband IQ)
    channel.py       # AWGN channel
    receiver.py      # FM demodulator
    pipeline.py      # block composition
    metrics.py       # output SNR estimate, RMS
  streamlit_app.py   # UI entry point
```

## Roadmap

- **Phase 1 (current)** — FM tx/rx + AWGN, single-shot UI
- **Phase 2** — STOI/PESQ, scenario YAML, batch sweeps over SNR
- **Phase 3** — coloured/impulsive noise, fading, multipath, frequency offset, interferers
- **Phase 4** — realistic TX/RX (phase noise, AGC, squelch, IF filters)
- **Phase 5** — AM/SSB and digital modes (FSK/PSK) with BER/FER
- **Phase 6** — Monte Carlo, dataset generation
