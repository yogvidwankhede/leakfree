"""AUC with uncertainty that respects who the rows belong to.

Ratings from one user are not independent draws, so resampling rows understates the
variance. `bootstrap` resamples whole clusters (users). Passing two clusterings gives the
"pigeonhole" bootstrap for crossed data (users x items; Owen, 2007).

The intervals are conditional on the fitted models and on the test period: they describe
sampling of users (and items), not retraining noise or drift over time.
"""
import numpy as np


class WeightedAUC:
    """ROC AUC under integer or float row weights. Sorts once, so each call is O(n)."""

    def __init__(self, y, score):
        y, score = np.asarray(y), np.asarray(score)
        self.order = np.argsort(score, kind="stable")
        s = score[self.order]
        self.y = y[self.order].astype(float)
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])  # one per tie group

    def __call__(self, weight=None):
        w = np.ones_like(self.y) if weight is None else np.asarray(weight, float)[self.order]
        pos = np.add.reduceat(w * self.y, self.starts)
        neg = np.add.reduceat(w * (1 - self.y), self.starts)
        below = np.cumsum(neg) - neg
        total = pos.sum() * neg.sum()
        return float((pos * (below + 0.5 * neg)).sum() / total) if total else float("nan")


def grouped_auc(y, score, group):
    """Mean per-group AUC weighted by group size (GAUC), over groups holding both classes."""
    y, score, group = np.asarray(y), np.asarray(score), np.asarray(group)
    _, g = np.unique(group, return_inverse=True)
    order = np.lexsort((score, g))
    g, s, t = g[order], score[order], y[order].astype(float)
    new = np.r_[True, (g[1:] != g[:-1]) | (s[1:] != s[:-1])]  # tie groups within a group
    starts = np.flatnonzero(new)
    size = np.diff(np.r_[starts, len(g)])
    pos = np.add.reduceat(t, starts)
    neg = size - pos
    owner = g[starts]
    n_group = int(g[-1]) + 1
    group_neg = np.bincount(owner, neg, n_group)
    group_pos = np.bincount(owner, pos, n_group)
    below = np.cumsum(neg) - neg - (np.cumsum(group_neg) - group_neg)[owner]
    wins = np.bincount(owner, pos * (below + 0.5 * neg), n_group)
    ok = (group_pos > 0) & (group_neg > 0)
    auc = wins[ok] / (group_pos[ok] * group_neg[ok])
    return float(np.average(auc, weights=(group_pos + group_neg)[ok]))


def cluster_weights(clusters, n, seed=0):
    """Yield `n` row-weight vectors. Each clustering is resampled with replacement and the
    multiplicities are multiplied across clusterings."""
    r = np.random.default_rng(seed)
    codes = [np.unique(np.asarray(c), return_inverse=True)[1] for c in clusters]
    sizes = [int(c.max()) + 1 for c in codes]
    for _ in range(n):
        w = 1.0
        for code, k in zip(codes, sizes):
            w = w * np.bincount(r.integers(0, k, k), minlength=k)[code]
        yield w


def bootstrap(y, scores, clusters, n=1000, seed=0, pairs=(), level=0.95):
    """Percentile intervals for each score's AUC and for each paired difference `a-b`."""
    aucs = {name: WeightedAUC(y, s) for name, s in scores.items()}
    draws = {name: np.empty(n) for name in aucs}
    for i, w in enumerate(cluster_weights(clusters, n, seed)):
        for name, auc in aucs.items():
            draws[name][i] = auc(w)
    for a, b in pairs:
        draws[f"{a}-{b}"] = draws[a] - draws[b]
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    return {name: [float(v) for v in np.nanquantile(d, q)] for name, d in draws.items()}
