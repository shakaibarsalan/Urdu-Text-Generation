import numpy as np
import pytest

from urdu_textgen.data import PAD, CharVocab, load_lines, make_windows, split_lines

LINES = ["بس اتنی سی بات ہے۔", "یہ ایک جملہ ہے۔", "اردو میں لکھا گیا متن", "ایک اور سطر یہاں ہے۔"]


def test_vocab_round_trip_keeps_urdu_punctuation():
    vocab = CharVocab.build(LINES)
    for line in LINES:
        assert vocab.decode(vocab.encode(line)) == line
    assert "۔" in vocab.index
    assert PAD not in vocab.index.values()


def test_vocab_skips_unknown_characters():
    vocab = CharVocab.build(["اب"])
    assert vocab.decode(vocab.encode("اxب")) == "اب"


def test_vocab_save_and_load(tmp_path):
    vocab = CharVocab.build(LINES)
    vocab.save(tmp_path / "vocab.json")
    again = CharVocab.load(tmp_path / "vocab.json")
    assert again.chars == vocab.chars and len(again) == len(vocab)


def test_windows_match_the_notebook_loop():
    vocab = CharVocab.build(LINES)
    seq = 5
    X, y = make_windows(LINES, vocab, seq)
    expected = []
    for line in LINES:  # the loop from the notebook
        enc = vocab.encode(line)
        for i in range(seq, len(enc)):
            expected.append(enc[i - seq:i + 1])
    expected = np.array(expected)
    assert np.array_equal(X, expected[:, :-1]) and np.array_equal(y, expected[:, -1])
    assert X.dtype == np.int32 and y.ndim == 1


def test_short_lines_give_no_windows():
    vocab = CharVocab.build(["ab"])
    X, y = make_windows(["ab"], vocab, 5)
    assert X.shape == (0, 5) and y.shape == (0,)


def test_split_holds_out_whole_lines():
    lines = ["line %d" % i for i in range(100)]
    train, val = split_lines(lines, 0.1, seed=1)
    assert len(val) == 10 and len(train) == 90
    assert not set(train) & set(val)
    assert split_lines(lines, 0.1, seed=1) == (train, val)


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        split_lines(["a"], 1.0)


def test_load_lines_from_txt(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("پہلی سطر\n\n  دوسری سطر  \n", encoding="utf-8")
    assert load_lines(f) == ["پہلی سطر", "دوسری سطر"]
