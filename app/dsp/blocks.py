from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Block(ABC):
    """A single processing stage in the radio chain."""

    name: str = "Block"

    @abstractmethod
    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        ...
