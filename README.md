# leakfree

Point-in-time features (each row sees only strictly earlier events), and a measurement of how
much the usual shortcut, aggregating over the whole table, inflates offline results.

## Results
MovieLens-1M, predict rating >= 4, first 80% of time for training, last 20% for testing.

| Model | AUC reported offline with leakage | Same model in production | Trained point-in-time |
|---|---|---|---|
| Logistic regression | 0.793 | 0.778 | 0.780 |
| Boosted trees | 0.794 | 0.780 | 0.781 |

**Finding.** Leakage overstated AUC by about 0.015 (95% bootstrap interval 0.014 to 0.016),
and the leaky model was slightly worse in production than the honest one.

    pip install -r requirements.txt
    curl -LO https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip ml-1m.zip -d data
    python -m leakfree.experiment

## Limits
Two feature families. The interval resamples rows, not users, so it is likely too narrow.
The dataset is not redistributed here.
