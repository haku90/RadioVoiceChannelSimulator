from __future__ import annotations

from typing import BinaryIO, Union

import numpy as np
import soundfile as sf


def load_wav(source: Union[str, BinaryIO]) -> tuple[np.ndarray, int]:
    """Load a WAV file as mono float32 in [-1, 1], peak-normalised to 0.95."""
    audio, sr = sf.read(source, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    peak = float(np.max(np.abs(audio))) or 1.0
    return (audio / peak * 0.95).astype(np.float32), int(sr)
