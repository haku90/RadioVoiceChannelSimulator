# Radio Voice Channel Simulator

Interactive simulator of a voice link over a radio channel: **source → modulator → multipath/Doppler channel → AWGN → demodulator**. Upload a mono WAV, pick a modulation and a propagation scenario, listen to the result and read objective metrics. Live instance: https://radiovoicesimulator.sq3ah.pl (PL/EN).

## What is implemented

| Stage | Status |
|---|---|
| FM (NFM 12.5 kHz / WFM 25 kHz) with pre-/de-emphasis and squelch | done |
| AM (adjustable modulation index) and SSB (USB/LSB) | done |
| AWGN channel (channel SNR −20…40 dB) | done |
| Multipath channel per band (HF / VHF / UHF) with scenario profiles (LOS, suburban, urban dense, forest, …), Rician K-factor, scatterer Doppler and mobility Doppler (0–120 km/h at the virtual carrier) | done |
| Metrics: RMS, signal gain, output SNR estimate, **STOI** intelligibility | done |
| **SNR sweep**: STOI and output SNR vs. channel SNR for several modulations in the same channel | done |
| Waveform / spectrum / spectrogram views, PL/EN UI | done |
| PESQ, scenario YAML and batch runs, realistic RX impairments (IF filter, AGC, phase noise), digital modes (FSK/PSK with BER) | planned |

## Quick start

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
streamlit run app/streamlit_app.py
```

The server deployment runs the same command as a systemd unit (`radiovoicesimulator.service`, port 8510 behind Caddy).

## Project layout

```
app/
  dsp/
    blocks.py        # Block ABC (process(x, sr) -> y)
    source.py        # WAV loader (mono, normalised)
    transmitter.py   # FM / AM / SSB modulators (baseband IQ), pre-emphasis
    channel.py       # bands, scenario profiles, MultipathChannel (taps, K, Doppler), AWGNChannel
    receiver.py      # FM / AM / SSB demodulators, de-emphasis, audio LPF, squelch
    pipeline.py      # block composition
    metrics.py       # RMS, signal gain, output SNR estimate, STOI
  i18n.py            # PL/EN strings
  streamlit_app.py   # UI entry point
```

## Notes on the metrics

* **STOI** (Taal et al., 2011, via `pystoi`) predicts speech intelligibility in 0–1 from the clean input and the demodulated output. Rough reading: ≥0.9 excellent, ≈0.75 good, ≈0.6 fair, <0.5 mostly unintelligible. The DSP chain is zero-lag (zero-phase filtering), so no alignment step is needed.
* **Output SNR (est.)** is a least-squares projection of the output onto the input; it is a distortion measure, not a channel-SNR estimate, and can be low even when speech is still intelligible (e.g. FM with emphasis changes the spectral balance).
* The SNR sweep re-runs the whole chain for every point with the current sidebar parameters (deviation, AM index, emphasis, LPF, scenario, mobility, seed).
