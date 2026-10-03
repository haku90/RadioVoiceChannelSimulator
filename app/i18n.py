from __future__ import annotations

from typing import Dict

LANGUAGES = {"en": "English", "pl": "Polski"}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        # general
        "title": "Radio Voice Channel Simulator",
        "language_label": "Language / Język",
        # sidebar headers
        "parameters": "Parameters",
        "modulation": "Modulation",
        "channel": "Channel",
        "receiver": "Receiver",
        # mode
        "mode": "Mode",
        "nfm_deviation": "NFM deviation [Hz]",
        "nfm_deviation_help": (
            "Narrowband FM, typical for 12.5 kHz channel spacing "
            "(PMR446, marine VHF, amateur narrow FM)."
        ),
        "wfm_deviation": "WFM deviation [Hz]",
        "wfm_deviation_help": (
            "Wideband FM for voice, 25 kHz channel spacing "
            "(amateur FM voice, older PMR). Not broadcast-grade (±75 kHz)."
        ),
        "am_index": "AM modulation index",
        # channel
        "frequency_band": "Frequency band",
        "propagation_scenario": "Propagation scenario",
        "virtual_carrier": "Virtual carrier frequency [MHz]",
        "virtual_carrier_help": (
            "Used for multipath phase calculation — bounded to the selected band."
        ),
        "channel_snr": "Channel SNR [dB]",
        "mobility": "Mobility (TX/RX speed)",
        "mobility_stationary": "Stationary",
        "mobility_help": (
            "Platform speed used for Doppler: fd = v/c · fc. "
            "Combined in RMS with the scenario's residual scatterer Doppler."
        ),
        "rng_seed": "RNG seed",
        # tx / rx shaping
        "preemphasis": "Pre-emphasis τ [µs]",
        "preemphasis_help": (
            "TX high-frequency boost (0 = off). Standard NBFM voice: 750 µs. "
            "Matched to RX de-emphasis, voice stays flat and treble noise is reduced."
        ),
        "deemphasis": "De-emphasis τ [µs]",
        "deemphasis_help": (
            "RX high-frequency cut (0 = off). Flattens the parabolic FM-demod "
            "noise spectrum so hiss sits below voice. Match to TX pre-emphasis."
        ),
        "squelch": "Squelch (HF-noise RMS)",
        "squelch_help": (
            "Noise-detect squelch — measures demodulator noise above the voice "
            "band (4–8 kHz) and mutes when it exceeds this RMS. 0 = off. "
            "Typical open points: ≈0.25 at SNR 20 dB, 0.35 at 10 dB, 0.6 at 6 dB."
        ),
        # receiver
        "audio_lpf": "Audio LPF cutoff [Hz]",
        # main
        "upload_wav": "Upload a WAV file (mono preferred)",
        "upload_hint": "Upload a WAV file in the sidebar area above to run the simulation.",
        "input_caption": "Input — source audio (before transmitter)",
        "output_caption": "Output — recovered audio (after receiver)",
        "download_wav": "Download output WAV",
        # metrics
        "duration": "Duration",
        "input_rms": "Input RMS",
        "output_rms": "Output RMS",
        "signal_gain": "Signal gain",
        "signal_gain_help": (
            "Gain applied to the signal component only (noise-independent). "
            "Total output/input level change: {total:+.1f} dB — "
            "difference comes from added noise."
        ),
        "output_snr": "Output SNR (est.)",
        # tabs
        "tab_waveform": "Waveform",
        "tab_fft": "FFT (input vs output)",
        "tab_spectrogram": "Spectrogram",
        "tab_sweep": "SNR sweep",
        "use_sample": "…or use the built-in Polish speech sample (synthetic voice, CC0)",
        "sample_caption": "Built-in sample: synthetic Polish speech (Piper TTS, CC0 voice), 9 s, 16 kHz.",
        # STOI / sweep
        "stoi": "STOI",
        "stoi_help": (
            "Short-Time Objective Intelligibility (0-1): predicted speech "
            "intelligibility of the output vs. the clean input. ~0.9+ excellent, "
            "~0.75 good, ~0.6 fair, <0.5 mostly unintelligible."
        ),
        "sweep_intro": (
            "Runs the current channel for a range of SNR values and plots "
            "intelligibility (STOI) and output SNR. Compare modes under the same channel."
        ),
        "sweep_modes": "Modes to compare",
        "sweep_range": "SNR range [dB]",
        "sweep_step": "Step [dB]",
        "sweep_run": "Run sweep",
        "sweep_running": "Simulating {n} runs...",
        "sweep_stoi_axis": "STOI",
        "sweep_snr_axis": "Channel SNR [dB]",
        "sweep_out_snr_axis": "Output SNR (est.) [dB]",
        "sweep_current": "current settings",
        "sweep_note": (
            "Each point is one run of the full chain on the uploaded audio with the "
            "selected channel; modulation parameters are the sidebar values "
            "(deviation, AM index, emphasis, LPF)."
        ),
        # waveform
        "normalize_label": "Normalize each waveform to its peak",
        "normalize_help": (
            "Off: absolute amplitude (real channel gain visible). "
            "On: both peaks scaled to 1 for shape comparison."
        ),
        "amplitude": "Amplitude",
        "amplitude_normalised": "Amplitude (normalised)",
        "time_s": "Time [s]",
        "frequency_hz": "Frequency [Hz]",
        "magnitude_db": "Magnitude [dB]",
        "input_label": "Input",
        "output_label": "Output",
        # band descriptions
        "band_desc_HF (3–30 MHz)": (
            "Short-wave: ground wave at short range, ionospheric skywave at DX."
        ),
        "band_desc_VHF (30–300 MHz)": (
            "Line-of-sight plus diffraction; marine, aviation, 2m amateur."
        ),
        "band_desc_UHF (300 MHz–3 GHz)": (
            "Predominantly LOS, dense short-delay multipath; PMR, 70cm, cellular."
        ),
        # scenario names (English keys are also English display)
        "scenario_Ground wave (LOS)": "Ground wave (LOS)",
        "scenario_Ionospheric (single hop)": "Ionospheric (single hop)",
        "scenario_Ionospheric (multi-hop)": "Ionospheric (multi-hop)",
        "scenario_Open terrain (LOS)": "Open terrain (LOS)",
        "scenario_Urban": "Urban",
        "scenario_Hilly / mountainous": "Hilly / mountainous",
        "scenario_Suburban": "Suburban",
        "scenario_Urban dense": "Urban dense",
        "scenario_Dense forest": "Dense forest",
        # scenario descriptions
        "scenario_desc_Ground wave (LOS)": "Direct ground wave over short distance, no skywave.",
        "scenario_desc_Ionospheric (single hop)": "Ground wave plus 1-hop ionospheric bounce (~2 ms delay).",
        "scenario_desc_Ionospheric (multi-hop)": "Ground + 1-hop + 2-hop, strong variability (nighttime DX).",
        "scenario_desc_Open terrain (LOS)": "Strong LOS with weak ground bounce.",
        "scenario_desc_Urban": "Building reflections, narrow streets, 1–3 µs spread.",
        "scenario_desc_Hilly / mountainous": "Distant hillside reflections, up to ~20 µs delay spread.",
        "scenario_desc_Suburban": "Mixed residential, moderate scattering.",
        "scenario_desc_Urban dense": "COST-207 TU-like: building reflections, 1–3 µs spread.",
        "scenario_desc_Dense forest": "Heavy foliage absorption (+10 dB) and weak scatter.",
    },
    "pl": {
        # general
        "title": "Symulator radiowego kanału głosowego",
        "language_label": "Language / Język",
        # sidebar headers
        "parameters": "Parametry",
        "modulation": "Modulacja",
        "channel": "Kanał",
        "receiver": "Odbiornik",
        # mode
        "mode": "Tryb",
        "nfm_deviation": "Dewiacja NFM [Hz]",
        "nfm_deviation_help": (
            "FM wąskopasmowa, kanał 12.5 kHz "
            "(PMR446, VHF morski, amatorski wąski FM)."
        ),
        "wfm_deviation": "Dewiacja WFM [Hz]",
        "wfm_deviation_help": (
            "FM szerokopasmowa do głosu, kanał 25 kHz "
            "(amatorski FM, starszy PMR). Nie radiofoniczna (±75 kHz)."
        ),
        "am_index": "Indeks modulacji AM",
        # channel
        "frequency_band": "Pasmo częstotliwości",
        "propagation_scenario": "Scenariusz propagacji",
        "virtual_carrier": "Wirtualna częstotliwość nośna [MHz]",
        "virtual_carrier_help": (
            "Używana do wyliczenia fazy multipathu — ograniczona do wybranego pasma."
        ),
        "channel_snr": "SNR kanału [dB]",
        "mobility": "Mobilność (prędkość TX/RX)",
        "mobility_stationary": "Stacjonarnie",
        "mobility_help": (
            "Prędkość platformy dla Dopplera: fd = v/c · fc. "
            "Sumowana RMS z resztkowym Dopplerem scenariusza od ruchu rozpraszaczy."
        ),
        "rng_seed": "Ziarno RNG",
        # tx / rx shaping
        "preemphasis": "Pre-emfaza τ [µs]",
        "preemphasis_help": (
            "Podbicie HF na TX (0 = wyłączone). Standard NBFM głos: 750 µs. "
            "Dopasowane do de-emfazy na RX — głos zostaje płaski, szum w treble spada."
        ),
        "deemphasis": "De-emfaza τ [µs]",
        "deemphasis_help": (
            "Tłumienie HF na RX (0 = wyłączone). Spłaszcza trójkątne widmo szumu "
            "po demodulacji FM, żeby syk leżał pod głosem. Dopasuj do pre-emfazy TX."
        ),
        "squelch": "Squelch (RMS szumu HF)",
        "squelch_help": (
            "Squelch z detekcją szumu — mierzy szum demodulatora nad pasmem "
            "głosu (4–8 kHz) i wycisza gdy RMS przekroczy próg. 0 = wyłączony. "
            "Typowe punkty otwarcia: ≈0.25 dla SNR 20 dB, 0.35 dla 10 dB, 0.6 dla 6 dB."
        ),
        # receiver
        "audio_lpf": "Częstotliwość odcięcia LPF audio [Hz]",
        # main
        "upload_wav": "Wgraj plik WAV (mono preferowane)",
        "upload_hint": "Wgraj plik WAV w panelu bocznym powyżej, żeby uruchomić symulację.",
        "input_caption": "Wejście — sygnał źródłowy (przed nadajnikiem)",
        "output_caption": "Wyjście — sygnał odzyskany (po odbiorniku)",
        "download_wav": "Pobierz WAV wyjścia",
        # metrics
        "duration": "Długość",
        "input_rms": "RMS wejścia",
        "output_rms": "RMS wyjścia",
        "signal_gain": "Wzmocnienie sygnału",
        "signal_gain_help": (
            "Wzmocnienie zastosowane tylko do składowej sygnału (niezależne od szumu). "
            "Całkowita zmiana poziomu wyjście/wejście: {total:+.1f} dB — "
            "różnica pochodzi z dodanego szumu."
        ),
        "output_snr": "Estymata SNR wyjścia",
        # tabs
        "tab_waveform": "Przebieg",
        "tab_fft": "FFT (wejście vs wyjście)",
        "tab_spectrogram": "Spektrogram",
        "tab_sweep": "Przemiatanie SNR",
        "use_sample": "…albo użyj wbudowanej próbki mowy po polsku (głos syntetyczny, CC0)",
        "sample_caption": "Wbudowana próbka: syntetyczna mowa polska (Piper TTS, głos CC0), 9 s, 16 kHz.",
        # STOI / sweep
        "stoi": "STOI",
        "stoi_help": (
            "Short-Time Objective Intelligibility (0-1): przewidywana zrozumiałość "
            "mowy na wyjściu względem czystego wejścia. ~0,9+ doskonała, "
            "~0,75 dobra, ~0,6 dostateczna, <0,5 w większości niezrozumiała."
        ),
        "sweep_intro": (
            "Przepuszcza nagranie przez bieżący kanał dla zakresu SNR i rysuje "
            "zrozumiałość (STOI) oraz SNR wyjścia. Porównaj modulacje w tym samym kanale."
        ),
        "sweep_modes": "Modulacje do porównania",
        "sweep_range": "Zakres SNR [dB]",
        "sweep_step": "Krok [dB]",
        "sweep_run": "Uruchom przemiatanie",
        "sweep_running": "Symulacja {n} przebiegów...",
        "sweep_stoi_axis": "STOI",
        "sweep_snr_axis": "SNR kanału [dB]",
        "sweep_out_snr_axis": "SNR wyjścia (est.) [dB]",
        "sweep_current": "bieżące ustawienia",
        "sweep_note": (
            "Każdy punkt to jeden przebieg całego toru na wgranym nagraniu z wybranym "
            "kanałem; parametry modulacji są wzięte z panelu bocznego "
            "(dewiacja, głębokość AM, emfaza, LPF)."
        ),
        # waveform
        "normalize_label": "Normalizuj każdy przebieg do swojego maksimum",
        "normalize_help": (
            "Wyłączone: amplituda bezwzględna (widoczne wzmocnienie kanału). "
            "Włączone: oba szczyty przeskalowane do 1 dla porównania kształtu."
        ),
        "amplitude": "Amplituda",
        "amplitude_normalised": "Amplituda (znormalizowana)",
        "time_s": "Czas [s]",
        "frequency_hz": "Częstotliwość [Hz]",
        "magnitude_db": "Magnituda [dB]",
        "input_label": "Wejście",
        "output_label": "Wyjście",
        # band descriptions
        "band_desc_HF (3–30 MHz)": (
            "Fale krótkie: fala przyziemna na bliskie odległości, jonosferyczna na DX."
        ),
        "band_desc_VHF (30–300 MHz)": (
            "Linia wzroku plus dyfrakcja; morski, lotniczy, amatorski 2m."
        ),
        "band_desc_UHF (300 MHz–3 GHz)": (
            "Głównie LOS, gęsta krótko-opóźnieniowa wielodrogowość; PMR, 70 cm, sieci komórkowe."
        ),
        # scenario names
        "scenario_Ground wave (LOS)": "Fala przyziemna (LOS)",
        "scenario_Ionospheric (single hop)": "Jonosferyczny (jednoskok)",
        "scenario_Ionospheric (multi-hop)": "Jonosferyczny (wieloskok)",
        "scenario_Open terrain (LOS)": "Teren otwarty (LOS)",
        "scenario_Urban": "Miasto",
        "scenario_Hilly / mountainous": "Pagórkowaty / górski",
        "scenario_Suburban": "Podmiejski",
        "scenario_Urban dense": "Miasto gęste",
        "scenario_Dense forest": "Gęsty las",
        # scenario descriptions
        "scenario_desc_Ground wave (LOS)": "Bezpośrednia fala przyziemna, krótkie odległości, bez fali jonosferycznej.",
        "scenario_desc_Ionospheric (single hop)": "Fala przyziemna plus pojedynczy skok jonosferyczny (~2 ms opóźnienia).",
        "scenario_desc_Ionospheric (multi-hop)": "Przyziemna + 1-skok + 2-skoki, silna zmienność (DX nocą).",
        "scenario_desc_Open terrain (LOS)": "Silny LOS ze słabym odbiciem od ziemi.",
        "scenario_desc_Urban": "Odbicia od budynków, wąskie ulice, rozrzut opóźnień 1–3 µs.",
        "scenario_desc_Hilly / mountainous": "Odbicia od dalekich zboczy, do ~20 µs rozrzutu opóźnień.",
        "scenario_desc_Suburban": "Mieszane osiedla, umiarkowane rozpraszanie.",
        "scenario_desc_Urban dense": "Wg COST-207 TU: odbicia od budynków, rozrzut 1–3 µs.",
        "scenario_desc_Dense forest": "Mocne tłumienie listowia (+10 dB) i słabe rozpraszanie.",
    },
}


def t(key: str, lang: str = "en", **fmt) -> str:
    """Translate a key. Falls back to English if missing, then to the key itself."""
    table = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    value = table.get(key) or TRANSLATIONS["en"].get(key, key)
    return value.format(**fmt) if fmt else value
