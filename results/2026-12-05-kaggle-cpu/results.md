17814 lines: 16033 train, 1781 held out. 511519 training windows, 54615 validation windows. 148 characters in the vocabulary. Seed 42, batch 128, 10 epochs, 20-char window, 128-dim embedding, 128 units.

| Model | Train acc | Val acc | Train loss | Val loss | Val perplexity | Best val epoch | s/epoch |
|---|---|---|---|---|---|---|---|
| GRU | 0.5315 | 0.5098 | 1.6614 | 1.7599 | 5.81 | 10 of 10 | 177 |
| LSTM | 0.5153 | 0.5019 | 1.7298 | 1.7874 | 5.97 | 10 of 10 | 180 |
| SimpleRNN | 0.5000 | 0.4870 | 1.7935 | 1.8497 | 6.36 | 10 of 10 | 74 |
