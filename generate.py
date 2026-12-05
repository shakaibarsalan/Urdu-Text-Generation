#!/usr/bin/env python3
"""Write Urdu text with a model saved by train.py.

  python generate.py --run runs/gru --seed "بس اتنی سی بات" --chars 40 --temperature 0.7 -n 5
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from urdu_textgen.data import CharVocab
from urdu_textgen.sample import generate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a folder from train.py, with model.keras and vocab.json")
    p.add_argument("--seed", default="بس اتنی سی بات", help="the text to continue")
    p.add_argument("--chars", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("-n", type=int, default=5, help="how many continuations")
    p.add_argument("--random-seed", type=int, default=None, help="set it to get the same output again")
    args = p.parse_args(argv)

    import keras

    run = Path(args.run)
    model = keras.models.load_model(run / "model.keras")
    vocab = CharVocab.load(run / "vocab.json")
    seq_length = model.input_shape[1]
    skipped = sorted({c for c in args.seed if c not in vocab.index})
    if skipped:
        print("Not in the vocabulary, skipped: %s" % " ".join(skipped))
    rng = np.random.default_rng(args.random_seed)
    for i in range(args.n):
        print("%d: %s" % (i + 1, generate(model, vocab, args.seed, args.chars, args.temperature, seq_length, rng)))


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
