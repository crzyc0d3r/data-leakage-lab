"""Three ways data leakage sneaks into ML pipelines, each shown side by side
with the leak-safe version so the score inflation is measurable, not
hypothetical.

1. Preprocessing leakage: fitting a transform (here, feature selection) on the
   full dataset before cross-validation.
2. Temporal leakage: shuffling time-series data so the model gets to
   interpolate between past and future instead of extrapolating.
3. Target leakage: a feature that is secretly derived from the outcome.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline

SEED = 0


def banner(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ---------------------------------------------------------------------------
# 1) Preprocessing leakage
# ---------------------------------------------------------------------------

def preprocessing_leakage():
    banner("1) Preprocessing leakage: feature selection before the split")
    rng = np.random.default_rng(SEED)

    # Pure noise: 120 samples, 5000 random features, random binary labels.
    # The honest accuracy of ANY model here is 50%.
    X = rng.normal(size=(120, 5000))
    y = rng.integers(0, 2, size=120)

    clf = LogisticRegression(max_iter=2000)

    # LEAKY: pick the 20 features most correlated with y using ALL rows,
    # then cross-validate. The selector already peeked at the test folds.
    X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
    leaky = cross_val_score(clf, X_selected, y, cv=5).mean()

    # SAFE: put the selector inside a Pipeline so it is re-fit on each
    # training fold only. Statistics never flow from test to train.
    safe_pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000))
    safe = cross_val_score(safe_pipe, X, y, cv=5).mean()

    print(f"data is PURE NOISE, so honest accuracy = 0.50")
    print(f"leaky (select on full data, then CV): {leaky:.2f}  <- fake skill")
    print(f"safe  (selection inside the CV pipeline): {safe:.2f}")


# ---------------------------------------------------------------------------
# 2) Temporal leakage
# ---------------------------------------------------------------------------

def temporal_leakage():
    banner("2) Temporal leakage: shuffled CV on time-series data")
    rng = np.random.default_rng(SEED)

    # A drifting series: trend + seasonality + noise. Features include the
    # timestamp, which a tree model can exploit under random shuffling.
    t = np.arange(700).astype(float)
    y = 0.05 * t + 3.0 * np.sin(t / 25.0) + rng.normal(scale=1.0, size=t.size)
    X = np.column_stack([t, np.sin(t / 25.0)])

    model = RandomForestRegressor(n_estimators=100, random_state=SEED)

    # LEAKY: random shuffling puts future rows in the training folds, so the
    # forest merely interpolates between neighbors it has already seen.
    shuffled_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    leaky = cross_val_score(model, X, y, cv=shuffled_cv, scoring="r2").mean()

    # SAFE: TimeSeriesSplit always trains on the past and tests on the
    # future, which is the only thing production will ever ask of the model.
    safe = cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=5), scoring="r2").mean()

    print(f"shuffled KFold R^2 (future leaks into train): {leaky:.2f}  <- fake skill")
    print(f"TimeSeriesSplit R^2 (train on past, test on future): {safe:.2f}")


# ---------------------------------------------------------------------------
# 3) Target leakage
# ---------------------------------------------------------------------------

def target_leakage():
    banner("3) Target leakage: a feature derived from the outcome")
    rng = np.random.default_rng(SEED)
    n = 3000

    # A churn-style problem: churn depends weakly on tenure and usage.
    tenure = rng.exponential(scale=24.0, size=n)
    usage = rng.normal(loc=10.0, scale=3.0, size=n)
    logit = 1.2 - 0.05 * tenure - 0.08 * usage + rng.normal(scale=0.8, size=n)
    churn = (logit > 0).astype(int)

    # The leak: "support tickets filed NEXT month". It is measured after the
    # prediction point and is mostly caused by the outcome itself.
    tickets_next_month = churn * rng.poisson(3.0, size=n) + rng.poisson(0.3, size=n)

    names = ["tenure", "usage", "tickets_next_month"]
    X_leaky = np.column_stack([tenure, usage, tickets_next_month])
    X_safe = np.column_stack([tenure, usage])

    split = int(0.7 * n)
    model = RandomForestClassifier(n_estimators=150, random_state=SEED)

    model.fit(X_leaky[:split], churn[:split])
    auc_leaky = roc_auc_score(churn[split:], model.predict_proba(X_leaky[split:])[:, 1])
    importances = dict(zip(names, model.feature_importances_))

    model_safe = RandomForestClassifier(n_estimators=150, random_state=SEED)
    model_safe.fit(X_safe[:split], churn[:split])
    auc_safe = roc_auc_score(churn[split:], model_safe.predict_proba(X_safe[split:])[:, 1])

    print(f"AUC with the leaked feature: {auc_leaky:.2f}  <- too good to be true")
    print(f"AUC with only legitimate features: {auc_safe:.2f}")
    print("\nfeature importances (the audit that catches it):")
    for name, imp in sorted(importances.items(), key=lambda kv: -kv[1]):
        flag = "  <- suspiciously dominant: inspect it!" if imp > 0.5 else ""
        print(f"  {name:<22} {imp:.2f}{flag}")


def main():
    preprocessing_leakage()
    temporal_leakage()
    target_leakage()
    print(
        "\nThe leak-safe recipe:\n"
        "  1. Split before you peek: no statistics computed on test rows.\n"
        "  2. Keep every transform inside the CV pipeline.\n"
        "  3. Respect chronology when the data has any.\n"
        "  4. Reject any feature unavailable at prediction time.\n"
        "  5. Audit feature importances: one overwhelming feature is a red flag."
    )


if __name__ == "__main__":
    main()
