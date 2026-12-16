# Three forms of data leakage and how to prevent them

Reproduce three forms of data leakage and measure how each affects
validation scores. Each experiment pairs a flawed pipeline with a
correction so you can compare them directly.

## What it does and why

A leaked feature or a careless split can make a worthless model look brilliant
in validation and then fail silently in production, because the information it
was quietly using no longer exists at prediction time. The dangerous part is how
subtle the leaks are. This lab makes each one concrete:

| Experiment | The leak | The tell | The fix |
|---|---|---|---|
| Preprocessing leakage | Feature selection fit on the *full* dataset before cross-validation | ~75% accuracy on **pure noise** (honest score: 50%) | Put every transform inside the CV `Pipeline` so it only sees training folds |
| Temporal leakage | Shuffled K-fold on a drifting time series | High R² from interpolating between past and future | `TimeSeriesSplit`: always train on the past, test on the future |
| Target leakage | A "support tickets *next month*" feature that is caused by the outcome | Near-perfect AUC and one feature dominating the importances | Drop any feature not available at prediction time; audit importances |

Everything is synthetic and seeded, so the inflated vs. honest scores reproduce
exactly.

Reference: [scikit-learn's guide to data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
and its [Pipeline docs](https://scikit-learn.org/stable/modules/compose.html).

![Three forms of data leakage and how to prevent them · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Responsibility |
|---|---|
| `leakage_lab.py` | All three experiments (`preprocessing_leakage`, `temporal_leakage`, `target_leakage`) plus the leak-safe checklist printed at the end |
| `requirements.txt` | numpy, scikit-learn |
| `.gitignore` | caches and artifacts |

## Run it

```bash
pip install -r requirements.txt
python leakage_lab.py
```

Expected output: three side-by-side comparisons — noise data scoring ~0.75 when
the selector peeks vs ~0.50 in a pipeline; shuffled-CV R² far above the honest
forward-in-time R²; and a churn model whose AUC and feature importances expose a
target-derived feature.
