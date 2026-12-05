"""The three models from the notebooks, written for Keras 3.

Same shape as before: Embedding, one recurrent layer, Dense softmax. Two
changes: `input_length` (deprecated in Keras 3) became an `Input` layer, and
the loss is sparse categorical cross-entropy, which gives the same numbers as
one-hot labels without building the one-hot matrix.
"""
from __future__ import annotations

CELLS = ("gru", "lstm", "simplernn")


def build_model(vocab_size: int, seq_length: int = 20, cell: str = "gru", embed_dim: int = 128, units: int = 128):
    import keras
    from keras import layers

    recurrent = {"gru": layers.GRU, "lstm": layers.LSTM, "simplernn": layers.SimpleRNN}
    if cell not in recurrent:
        raise ValueError("cell must be one of %s" % ", ".join(CELLS))
    model = keras.Sequential(
        [
            keras.Input(shape=(seq_length,), dtype="int32"),
            layers.Embedding(vocab_size, embed_dim),
            recurrent[cell](units),
            layers.Dense(vocab_size, activation="softmax"),
        ],
        name="urdu_char_%s" % cell,
    )
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model
