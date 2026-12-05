"""End-to-end on a tiny corpus: train every cell for one epoch, save, load, generate."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

keras = pytest.importorskip("keras")

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ["بس اتنی سی بات ہے اور کچھ نہیں۔", "یہ ایک چھوٹا سا جملہ ہے جو بار بار آتا ہے۔",
          "اردو میں لکھا گیا متن یہاں موجود ہے۔", "ایک اور سطر یہاں ہے تاکہ تربیت ہو سکے۔"] * 10


def test_build_model_every_cell():
    from urdu_textgen.model import CELLS, build_model

    for cell in CELLS:
        m = build_model(30, seq_length=8, cell=cell, embed_dim=8, units=8)
        assert m.output_shape == (None, 30)


def test_build_model_rejects_unknown_cell():
    from urdu_textgen.model import build_model

    with pytest.raises(ValueError):
        build_model(10, cell="transformer")


def test_train_then_generate(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("\n".join(CORPUS), encoding="utf-8")
    out = tmp_path / "runs"
    import train

    train.main(["--data", str(data), "--cell", "all", "--epochs", "1", "--seq-length", "8", "--embed", "8",
                "--units", "8", "--batch", "32", "--val-fraction", "0.25", "--out", str(out)])
    for cell in ("gru", "lstm", "simplernn"):
        m = json.loads((out / cell / "metrics.json").read_text(encoding="utf-8"))
        assert 0 <= m["val_accuracy"] <= 1 and m["val_perplexity"] > 1
        assert all(s.startswith("بس اتنی سی بات") for s in m["samples"])
    assert "Val acc" in (out / "results.md").read_text(encoding="utf-8")

    res = subprocess.run([sys.executable, str(ROOT / "generate.py"), "--run", str(out / "gru"), "-n", "2",
                          "--chars", "10", "--random-seed", "1"], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    assert res.stdout.count("بس اتنی سی بات") == 2
