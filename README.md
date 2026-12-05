# Urdu Text Generation

**Character- and word-level Urdu language models in Keras, with LSTM, GRU and SimpleRNN compared on the same data.**

![Training accuracy and loss for the character-level GRU, LSTM and SimpleRNN models](docs/images/char-level-training.png)

## What it does

You give it a short Urdu seed phrase. It keeps writing, one character or one word at a time.

There are two notebooks:

| Notebook | Predicts | Context window | Models |
|---|---|---|---|
| [`Text-Generation_Char-Level.ipynb`](Text-Generation_Char-Level.ipynb) | the next character | 20 characters | LSTM, SimpleRNN, GRU |
| [`Text-Generation_Word-Level.ipynb`](Text-Generation_Word-Level.ipynb) | the next word | 5 words | LSTM, SimpleRNN, GRU |

Every model gets the same seed, `بس اتنی سی بات`, and writes five continuations at temperature 0.7.

## How it works

1. **Load the corpus.** It's an Urdu text corpus from Kaggle: an `.xlsx` file with one line of text per row, in a `Text Lines` column. The word-level notebook uses a smaller version of it (`reduced-Urdu-Corpus.xlsx`).
2. **Tokenize.** The Keras `Tokenizer` runs with `filters=''`, so Urdu punctuation such as `۔` survives. It splits into characters (`char_level=True`) or words.
3. **Make training pairs.** A window slides over each line. The first *n* tokens are the input and the next token is the label, one-hot encoded.
4. **Train.** Each model is `Embedding → recurrent layer → Dense(softmax)`, trained with Adam on categorical cross-entropy. The three recurrent layers are swapped in one at a time.
5. **Generate.** `generate_text()` predicts a distribution and rescales it by temperature: `log(p) / T`, then softmax. It samples the next token, appends it, and repeats.

```python
def generate_text(seed_text, next_chars=100, temperature=1.0):
    for _ in range(next_chars):
        encoded = tokenizer.texts_to_sequences([seed_text])[-1]
        encoded = pad_sequences([encoded], maxlen=seq_length, truncating='pre')
        preds = model.predict(encoded, verbose=0)[0]
        preds = np.log(preds + 1e-8) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))
        next_index = np.random.choice(range(total_chars), p=preds)
        seed_text += tokenizer.index_word.get(next_index, '')
    return seed_text
```

## Results

The notebook runs were on a Kaggle Tesla T4. The numbers are copied from the training logs saved in the notebooks. They are **training** accuracy and loss; the notebooks don't hold out a validation set. Held-out numbers from a later run are [further down](#held-out-validation-december-2026).

**Character level.** Each model has a 128-unit embedding and a 128-unit recurrent layer. Each trained for 10 epochs, with 4,486 batches of 128 per epoch.

| Model | Final accuracy | Final loss | Time per epoch |
|---|---|---|---|
| **GRU** | **0.5304** | **1.6682** | ~22 s |
| LSTM | 0.5115 | 1.7560 | ~24 s |
| SimpleRNN | 0.5008 | 1.7987 | ~15 s |

GRU learned fastest and finished best. SimpleRNN was the quickest per epoch but plateaued first.

Sample continuations of `بس اتنی سی بات` (40 characters, T = 0.7), copied from the notebook output:

| Model | Output |
|---|---|
| GRU | بس اتنی سی بات کر دیا تو وہ ایک انہی اور ہم کیا جائے ۔ |
| LSTM | بس اتنی سی بات میں یہ انتظامہ کی جواب ہوتی ہے۔ متعلقہ |
| SimpleRNN | بس اتنی سی بات کرنے ہی ایک مقامات کی سرمایہ دیتے ہیں۔ا |

The models produce real Urdu words, correct spacing, sentence endings and plausible word order. The meaning doesn't hold together over a whole sentence, which is what you'd expect from a 20-character window.

### Held-out validation (December 2026)

`train.py` trained the three character-level models again with the notebook settings (10 epochs, batch 128, 20-character window, 128-dim embedding, 128 units), but held out 10% of the lines first: 1,781 of 17,814 lines that the models never trained on. It ran on a Kaggle CPU with TensorFlow 2.21, seed 42, at commit `0f3e1fe`. The full numbers, epoch by epoch, are in [`results/2026-12-05-kaggle-cpu/`](results/2026-12-05-kaggle-cpu/).

| Model | Train accuracy | Validation accuracy | Validation loss | Validation perplexity |
|---|---|---|---|---|
| **GRU** | 0.5315 | **0.5098** | **1.7599** | **5.81** |
| LSTM | 0.5153 | 0.5019 | 1.7874 | 5.97 |
| SimpleRNN | 0.5000 | 0.4870 | 1.8497 | 6.36 |

- The order holds on text the models never saw: GRU, then LSTM, then SimpleRNN.
- Validation accuracy is 1.3 to 2.2 points below training accuracy, so the models aren't just memorising the training lines.
- Validation loss was still going down at epoch 10 for all three, so more epochs would probably help.
- The vocabulary is built from the training lines only (148 characters). Characters that appear only in held-out lines are skipped.
- These epochs ran on a CPU (74 to 180 seconds each), so their times can't be compared with the T4 times above.

**Word level.** This was a much smaller experiment on the reduced corpus:

| Model | Setup | Final accuracy | Final loss |
|---|---|---|---|
| LSTM | 5-dim embedding, 5 units, 3 epochs | 0.0343 | 6.7479 |
| SimpleRNN | 64-dim, 64 units, 5 epochs | 0.0423 | 6.2137 |
| GRU | 128-dim, 128 units, 10 epochs | 0.0416 | 6.0605 |

With a large vocabulary and little text, the word-level models stay underfit. Their output is grammatical in places and mostly incoherent. That gap is the main finding: on a small Urdu corpus, character-level modelling works far better.

## Run it

The notebooks were written for Kaggle, which is the easiest place to run them: GPU on, corpus attached as a dataset.

To run locally:

```bash
git clone https://github.com/shakaibarsalan/Urdu-Text-Generation.git
cd Urdu-Text-Generation
pip install tensorflow pandas numpy matplotlib openpyxl jupyter
jupyter notebook
```

Then point the `pd.read_excel(...)` path in cell 1 at your copy of the corpus. Any `.xlsx` with a `Text Lines` column works, so you can train on your own Urdu text. A GPU helps: each character-level epoch took 15–25 seconds on a T4.

### Scripts

The notebooks are the original experiment and stay as they were. For new runs there are two scripts on a small package (`urdu_textgen/`), with the same models and settings:

```bash
pip install -r requirements.txt

# train GRU, LSTM and SimpleRNN, holding out 10% of the lines for validation
python train.py --data "Urdu Corpus.xlsx" --cell all

# write five continuations with a trained model
python generate.py --run runs/gru --seed "بس اتنی سی بات" --chars 40 --temperature 0.7
```

What changed from the notebooks:

- **Held-out validation.** `train.py` holds out whole lines, not windows. Neighbouring windows from one line share all but one character, so splitting by window would leak training text into validation. It reports validation accuracy, loss and perplexity next to the training numbers.
- **No deprecated Keras parts.** The character vocabulary is plain Python instead of the deprecated `Tokenizer`, and the models use an `Input` layer instead of `input_length`. The vocabulary is saved as JSON next to the model, so `generate.py` can load both.
- **Less memory.** Labels are integers with sparse cross-entropy instead of a one-hot matrix, which on this corpus was over half a million rows.
- **Sampling never picks the padding index.** In the notebooks it could, and that step added nothing to the text.
- **Repeatable.** `--seed` fixes the split, the weights and the sampling.

`--max-lines 2000 --epochs 2` gives a quick check on a laptop CPU. Tests run on every push (`pytest -q`).

Things worth changing:
- `seq_length` sets the context window.
- The embedding size and recurrent units set model capacity.
- `epochs` sets training length.
- `temperature` in `example()` trades safe text (low values) for more varied text (high values).

## Tech stack

Python 3.11 · TensorFlow / Keras · NumPy · pandas · Matplotlib · Jupyter on Kaggle (Tesla T4) · pytest · GitHub Actions

## License

The code is under the [MIT License](LICENSE). The Urdu corpus isn't included in this repo and stays under its original terms on Kaggle.

## Author

**Muhammad Shakaib Arsalan**: [shakaib.vercel.app](https://shakaib.vercel.app) · [LinkedIn](https://www.linkedin.com/in/shakaib-arsalan)
