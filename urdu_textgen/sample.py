"""Temperature sampling, as in the notebooks' `generate_text()`, with two fixes.

1. The padding index can no longer be drawn. In the notebooks it could, and
   it added nothing to the text, so a step was silently lost.
2. Sampling takes a NumPy Generator, so a run can be repeated exactly.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import PAD, CharVocab


def rescale(probs: np.ndarray, temperature: float) -> np.ndarray:
    """log(p) / T, then softmax. T below 1 sharpens the distribution, above 1 flattens it."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = np.log(np.asarray(probs, dtype="float64") + 1e-8) / temperature
    logits[PAD] = -np.inf
    logits -= logits[np.isfinite(logits)].max()
    out = np.exp(logits)
    return out / out.sum()


def sample_next(probs: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    p = rescale(probs, temperature)
    return int(rng.choice(len(p), p=p))


def left_pad(ids, seq_length: int) -> np.ndarray:
    ids = list(ids)[-seq_length:]
    return np.asarray([[PAD] * (seq_length - len(ids)) + ids], dtype=np.int32)


def generate(model, vocab: CharVocab, seed_text: str, n_chars: int = 40, temperature: float = 0.7,
             seq_length: int = 20, rng: Optional[np.random.Generator] = None) -> str:
    rng = rng or np.random.default_rng()
    ids = vocab.encode(seed_text)
    out = seed_text
    for _ in range(n_chars):
        probs = model.predict(left_pad(ids, seq_length), verbose=0)[0]
        nxt = sample_next(probs, temperature, rng)
        ids.append(nxt)
        out += vocab.decode([nxt])
    return out
