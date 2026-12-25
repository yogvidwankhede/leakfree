"""How much does feature leakage inflate offline AUC on MovieLens-1M?"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build, leaky_stats, past_stats


def load(path="data/ml-1m/ratings.dat"):
    df = pd.read_csv(path, sep="::", engine="python", names=["user", "item", "rating", "ts"])
    df["label"] = (df["rating"] >= 4).astype(int)
    return df.sort_values(["ts", "user", "item"], kind="stable").reset_index(drop=True)


def bootstrap_auc_gap(y, a, b, n=200, seed=0):
    r = np.random.default_rng(seed)
    gaps = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        gaps.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))]


def main():
    events = load()
    cut = int(0.8 * len(events))
    y = events["label"].to_numpy()
    prior = float(y[:cut].mean())
    models = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
        "boosted_trees": lambda: HistGradientBoostingClassifier(random_state=0),
    }
    honest = build(events, past_stats, prior)
    leaky = build(events, leaky_stats, prior)
    out = {"dataset": "MovieLens-1M", "train_rows": cut, "test_rows": len(events) - cut, "models": {}}
    for name, make in models.items():
        offline = make().fit(leaky[:cut], y[:cut])
        reported = offline.predict_proba(leaky[cut:])[:, 1]
        # In production the future is unavailable, so the leaky model is fed honest features.
        served = offline.predict_proba(honest[cut:])[:, 1]
        correct = make().fit(honest[:cut], y[:cut]).predict_proba(honest[cut:])[:, 1]
        out["models"][name] = {
            "auc_leaky_offline": roc_auc_score(y[cut:], reported),
            "auc_leaky_in_production": roc_auc_score(y[cut:], served),
            "auc_point_in_time": roc_auc_score(y[cut:], correct),
            "inflation_ci95": bootstrap_auc_gap(y[cut:], reported, served),
        }
    with open("results/movielens.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
