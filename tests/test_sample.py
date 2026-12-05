import numpy as np
import pytest

from urdu_textgen.data import PAD
from urdu_textgen.sample import left_pad, rescale, sample_next


def test_padding_is_never_sampled():
    probs = np.array([0.9, 0.05, 0.05])  # padding gets most of the mass
    rng = np.random.default_rng(0)
    assert all(sample_next(probs, 1.0, rng) != PAD for _ in range(500))


def test_rescale_is_a_distribution():
    p = rescale(np.array([0.1, 0.2, 0.3, 0.4]), 0.7)
    assert p[PAD] == 0 and abs(p.sum() - 1) < 1e-9


def test_low_temperature_sharpens():
    probs = np.array([0.0, 0.2, 0.3, 0.5])
    cold, hot = rescale(probs, 0.2), rescale(probs, 2.0)
    assert cold.argmax() == 3 and cold.max() > hot.max()


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        rescale(np.array([0.5, 0.5]), 0)


def test_same_seed_same_samples():
    probs = np.array([0.0, 0.25, 0.25, 0.25, 0.25])
    a = [sample_next(probs, 1.0, np.random.default_rng(7)) for _ in range(5)]
    b = [sample_next(probs, 1.0, np.random.default_rng(7)) for _ in range(5)]
    assert a == b


def test_left_pad():
    assert left_pad([5, 6], 4).tolist() == [[0, 0, 5, 6]]
    assert left_pad([1, 2, 3, 4, 5], 3).tolist() == [[3, 4, 5]]
