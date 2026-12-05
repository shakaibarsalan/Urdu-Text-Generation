"""Loading the corpus, a character vocabulary, and training windows.

The notebooks used the Keras `Tokenizer`, which Keras marks as deprecated.
This module does the same job in plain Python and NumPy, and the vocabulary
is saved as JSON next to the model, so generate.py can load both later.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

PAD = 0  # index 0 is reserved for left padding and is never predicted


def load_lines(path: str | Path, column: str = "Text Lines") -> List[str]:
    """Read one line of text per row from .xlsx, .csv or .txt. Empty rows are dropped."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        import pandas as pd

        lines = pd.read_excel(path)[column].astype(str).tolist()
    elif suffix == ".csv":
        import pandas as pd

        lines = pd.read_csv(path)[column].astype(str).tolist()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line and line.strip() and line.strip().lower() != "nan"]


def split_lines(lines: Sequence[str], val_fraction: float, seed: int = 42) -> Tuple[List[str], List[str]]:
    """Hold out whole lines, not windows.

    Neighbouring windows from one line overlap by all but one character, so a
    window-level split would leak training text into validation.
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    order = list(range(len(lines)))
    random.Random(seed).shuffle(order)
    n_val = int(round(len(lines) * val_fraction))
    val_idx = set(order[:n_val])
    train = [line for i, line in enumerate(lines) if i not in val_idx]
    val = [line for i, line in enumerate(lines) if i in val_idx]
    return train, val


class CharVocab:
    """Characters ordered by frequency. Index 0 is padding; unknown characters are skipped."""

    def __init__(self, chars: Iterable[str]):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def build(cls, lines: Iterable[str]) -> "CharVocab":
        counts = Counter()
        for line in lines:
            counts.update(line)
        return cls(c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def __len__(self) -> int:
        return len(self.chars) + 1  # + padding

    def encode(self, text: str) -> List[int]:
        return [self.index[c] for c in text if c in self.index]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.chars[i - 1] for i in ids if 0 < i <= len(self.chars))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])


def make_windows(lines: Iterable[str], vocab: CharVocab, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Slide a window over each line: `seq_length` characters in, the next one out.

    Labels are plain integers (for sparse cross-entropy), not one-hot rows. On
    the full corpus that is about 4 bytes a window instead of a few hundred.
    """
    xs, ys = [], []
    for line in lines:
        ids = np.asarray(vocab.encode(line), dtype=np.int32)
        if len(ids) <= seq_length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(ids, seq_length + 1)
        xs.append(windows[:, :-1])
        ys.append(windows[:, -1])
    if not xs:
        return np.zeros((0, seq_length), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    return np.concatenate(xs), np.concatenate(ys)
