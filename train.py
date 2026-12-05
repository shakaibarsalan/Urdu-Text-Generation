#!/usr/bin/env python3
"""Train the character-level models with a held-out validation set.

The notebooks report training accuracy only. This script holds out whole
lines of the corpus, trains on the rest with the notebook settings, and
reports validation accuracy, loss and perplexity next to the training numbers.

  python train.py --data "Urdu Corpus.xlsx" --cell all
  python train.py --data corpus.txt --cell gru --epochs 3 --max-lines 2000   # quick check

Each model gets runs/<cell>/ with model.keras, vocab.json and metrics.json,
and runs/results.md has the table for all models trained in that run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from urdu_textgen.data import CharVocab, load_lines, make_windows, split_lines
from urdu_textgen.model import CELLS, build_model
from urdu_textgen.sample import generate

SEED_TEXT = "بس اتنی سی بات"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help=".xlsx, .csv or .txt, one line of text per row")
    p.add_argument("--column", default="Text Lines", help="column name for .xlsx/.csv")
    p.add_argument("--cell", default="all", choices=CELLS + ("all",))
    p.add_argument("--seq-length", type=int, default=20)
    p.add_argument("--embed", type=int, default=128)
    p.add_argument("--units", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42, help="for the split, the weights and sampling")
    p.add_argument("--max-lines", type=int, default=0, help="use only the first N lines (0 = all)")
    p.add_argument("--out", default="runs")
    return p.parse_args(argv)


class EpochTimer:
    def __init__(self):
        self.times = []

    def callback(self):
        import keras

        timer = self

        class _CB(keras.callbacks.Callback):
            def on_epoch_begin(self, epoch, logs=None):
                self.t0 = time.time()

            def on_epoch_end(self, epoch, logs=None):
                timer.times.append(time.time() - self.t0)

        return _CB()


def train_one(cell, args, vocab, train_xy, val_xy, out_dir: Path):
    import keras

    keras.utils.set_random_seed(args.seed)
    model = build_model(len(vocab), args.seq_length, cell, args.embed, args.units)
    timer = EpochTimer()
    hist = model.fit(*train_xy, validation_data=val_xy, batch_size=args.batch, epochs=args.epochs,
                     callbacks=[timer.callback()], verbose=2).history
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    vocab.save(out_dir / "vocab.json")
    rng = np.random.default_rng(args.seed)
    samples = [generate(model, vocab, SEED_TEXT, 40, 0.7, args.seq_length, rng) for _ in range(3)]
    best = int(np.argmin(hist["val_loss"]))
    metrics = {
        "cell": cell,
        "epochs": args.epochs,
        "train_accuracy": hist["accuracy"][-1],
        "train_loss": hist["loss"][-1],
        "val_accuracy": hist["val_accuracy"][-1],
        "val_loss": hist["val_loss"][-1],
        "val_perplexity": math.exp(hist["val_loss"][-1]),
        "best_val_epoch": best + 1,
        "best_val_loss": hist["val_loss"][best],
        "seconds_per_epoch": float(np.mean(timer.times)),
        "history": hist,
        "samples": samples,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    return metrics


def results_table(all_metrics, info):
    rows = ["| Model | Train acc | Val acc | Train loss | Val loss | Val perplexity | Best val epoch | s/epoch |",
            "|---|---|---|---|---|---|---|---|"]
    for m in sorted(all_metrics, key=lambda m: m["val_loss"]):
        rows.append("| %s | %.4f | %.4f | %.4f | %.4f | %.2f | %d of %d | %.0f |" % (
            m["cell"].upper() if m["cell"] != "simplernn" else "SimpleRNN", m["train_accuracy"], m["val_accuracy"],
            m["train_loss"], m["val_loss"], m["val_perplexity"], m["best_val_epoch"], m["epochs"], m["seconds_per_epoch"]))
    return "\n".join([info, ""] + rows + [""])


def main(argv=None):
    args = parse_args(argv)
    lines = load_lines(args.data, args.column)
    if args.max_lines:
        lines = lines[: args.max_lines]
    train_lines, val_lines = split_lines(lines, args.val_fraction, args.seed)
    vocab = CharVocab.build(train_lines)  # built on training lines only
    train_xy = make_windows(train_lines, vocab, args.seq_length)
    val_xy = make_windows(val_lines, vocab, args.seq_length)
    info = ("%d lines: %d train, %d held out. %d training windows, %d validation windows. %d characters in the vocabulary. "
            "Seed %d, batch %d, %d epochs, %d-char window, %d-dim embedding, %d units." % (
                len(lines), len(train_lines), len(val_lines), len(train_xy[0]), len(val_xy[0]), len(vocab) - 1,
                args.seed, args.batch, args.epochs, args.seq_length, args.embed, args.units))
    print(info, flush=True)
    out = Path(args.out)
    cells = CELLS if args.cell == "all" else (args.cell,)
    all_metrics = [train_one(c, args, vocab, train_xy, val_xy, out / c) for c in cells]
    table = results_table(all_metrics, info)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()
