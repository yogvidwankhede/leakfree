"""Validate the detector against planted ground truth.

    python -m leakfree.validate     # writes results/detector.json (needs MovieLens-1M)
"""
import argparse
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

from . import catalog, data, planted
from .detector import KINDS, detect, replay_mismatch
from .experiment import environment
from .features import compute


def cases(events, probes=50):
    """Run every planted and clean feature; also score each column the data-only way, by how
    well it alone predicts the label."""
    rows = []
    y = events["label"].to_numpy()
    for leak, group in ((True, planted.LEAKS), (False, planted.CLEAN)):
        for case in group:
            build = case.build(events)
            found = detect(build, events, probes=probes, delay=case.delay).iloc[0]
            column = build(events).iloc[:, 0].fillna(-1).to_numpy(float)
            auc = roc_auc_score(y, column)
            rows.append({
                "name": case.name, "leak": leak, "expected_detectable": case.detectable,
                "flagged": bool(found["flagged"]),
                "probes_that_moved": [k for k in KINDS if found[k]],
                "first_probe": None if found["first_probe"] != found["first_probe"]
                else int(found["first_probe"]),
                "univariate_auc": float(max(auc, 1 - auc)),
            })
            print(rows[-1], flush=True)
    leaks = [r for r in rows if r["leak"]]
    clean = [r for r in rows if not r["leak"]]
    best_clean = max(r["univariate_auc"] for r in clean)
    return {"cases": rows, "rows": len(events), "probes": probes, "summary": {
        "leaks": len(leaks), "detected": sum(r["flagged"] for r in leaks),
        "clean": len(clean), "false_positives": sum(r["flagged"] for r in clean),
        "highest_clean_univariate_auc": best_clean,
        "leaks_above_it": sum(r["univariate_auc"] > best_clean for r in leaks),
    }}


def power(events, fractions=(0.1, 0.03, 0.01), probes=200, seeds=30):
    """Sparse leaks: share of seeds that found the leak within k probes, against 1-(1-p)^k,
    where p is the share of rows whose value reads their own label."""
    out = []
    ks = sorted({k for k in (1, 3, 10, 30, 100, 200, probes) if k <= probes})
    for fraction in fractions:
        build = planted.as_features(planted.sparse_self_leak(fraction))(events)
        chosen = ((events.index.to_numpy() * 2654435761) % 2**32) < fraction * 2**32
        p = float(chosen.mean())
        firsts = []
        for seed in range(seeds):
            firsts.append(detect(build, events, probes=probes, seed=seed)["first_probe"].iloc[0])
        out.append({
            "fraction": fraction, "leaking_rows": p, "seeds": seeds, "k": ks,
            "detected": [float(sum(f <= k for f in firsts) / seeds) for k in ks],
            "theory": [1 - (1 - p) ** k for k in ks],
        })
        print(out[-1], flush=True)
    return out


def model_features(events, probes=50):
    """The detector on this package's own features: correct ones and each leaky scenario."""
    out = {}
    label_rate = float(events["label"].mean())
    cutoff = int(events["ts"].quantile(0.8))
    point_in_time = lambda e: compute(catalog.ALL_FEATURES, e)
    found = detect(point_in_time, events, probes=probes)
    out["point_in_time"] = {"columns": len(found), "flagged": int(found["flagged"].sum())}
    for s in catalog.scenarios(cutoff, label_rate):
        if s.serving_change:
            served = compute(catalog.changed(catalog.ALL_FEATURES, **dict(s.serving_change)), events)
            mismatch = replay_mismatch(point_in_time(events), served)
            out[s.name] = {"columns": len(mismatch), "check": "replay",
                           "flagged": sum(v > 0 for v in mismatch.values()),
                           "mean_share_of_rows_differing": sum(mismatch.values()) / len(mismatch)}
            continue
        if s.offline_change:
            # the prior is a number computed from all the data, so it has to be recomputed
            # inside the function for perturbation to see it
            def build(e):
                return compute(catalog.changed(catalog.ALL_FEATURES,
                                               prior=float(e["label"].mean())), e)
        else:
            def build(e, visibility=s.offline):
                return compute(catalog.ALL_FEATURES, e, visibility=visibility)
        found = detect(build, events, probes=probes)
        out[s.name] = {"columns": len(found), "check": "perturbation",
                       "flagged": int(found["flagged"].sum())}
        print(s.name, out[s.name], flush=True)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results/detector.json")
    parser.add_argument("--rows", type=int, default=20_000)
    args = parser.parse_args(argv)
    events = data.load()
    head = events.iloc[: args.rows].reset_index(drop=True)
    payload = {
        "dataset": "MovieLens-1M", "environment": environment(),
        "planted": cases(head, probes=50),
        "power": power(events.iloc[:3000].reset_index(drop=True)),
        "model_features": model_features(head, probes=30),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n")


if __name__ == "__main__":
    main()
