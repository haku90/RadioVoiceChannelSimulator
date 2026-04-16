from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .blocks import Block


@dataclass
class Pipeline:
    blocks: List[Block] = field(default_factory=list)

    def run(self, x: np.ndarray, sr: int) -> np.ndarray:
        for block in self.blocks:
            x = block.process(x, sr)
        return x
