"""How much does each kind of leakage change offline results on MovieLens-1M?

    python -m leakfree.experiment                                  # configs/default.json
    python -m leakfree.experiment --config configs/smoke.json      # no data needed

For every scenario three numbers are measured on the same test period:
    offline     the model trained and evaluated on the scenario's features (what gets reported)
    production  that same model fed the features production can serve (what would happen)
    fixed       a model trained and evaluated on the serving features (what was available)
inflation = offline - production and cost = fixed - production.
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import catalog, config, data
from .features import POINT_IN_TIME, compute
from .stats import WeightedAUC, bootstrap, grouped_auc

ESTIMATORS = {
    "logistic": lambda seed, params: make_pipeline(
        StandardScaler(), LogisticRegression(**params)),
    "hist_gradient_boosting": lambda seed, params: HistGradientBoostingClassifier(
        **{"early_stopping": False, "random_state": seed, **params}),
}


def time_split(events, fraction):
    """First row of the test period: the split is a point in time, never inside a timestamp."""
    ts = events["ts"].to_numpy()
    return int(np.searchsorted(ts, ts[int(fraction * len(ts))], side="left"))


def matrix(events, features=catalog.ALL_FEATURES, visibility=POINT_IN_TIME):
    out = compute(features, events, visibility=visibility)
    for column in catalog.STATIC:
        out[column] = events[column].to_numpy()
    return out.astype(np.float32)


def fit_predict(cfg, model, x_train, y_train, *tests):
    spec = cfg["models"][model]
    estimator = ESTIMATORS[spec["type"]](cfg["seed"], spec.get("params", {}))
    estimator.fit(x_train, y_train)
    return [estimator.predict_proba(x)[:, 1] for x in tests]


def save_raw(cfg, name, **arrays):
    """Per-row predictions, so any metric or interval can be recomputed without refitting.
    They are row-aligned with the dataset and stay out of the repository."""
    if cfg["predictions_dir"]:
        Path(cfg["predictions_dir"]).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(cfg["predictions_dir"], f"{name}.npz"), **arrays)


def _scores(y, p, user):
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p), "gauc": grouped_auc(y, p, user)}


def evaluate(cfg, y, user, item, predictions, detailed=False):
    """Point metrics and user-clustered intervals for offline/production/fixed."""
    n_boot, seed = cfg["n_boot"], cfg["seed"]
    by_name = {k: _scores(y, p, user) for k, p in predictions.items()}
    pairs = [("offline", "production"), ("fixed", "production")]
    ci = bootstrap(y, predictions, [user], n=n_boot, seed=seed, pairs=pairs)
    out = {metric: {k: by_name[k][metric] for k in predictions}
           for metric in ("auc", "log_loss", "gauc")}
    out["inflation"] = out["auc"]["offline"] - out["auc"]["production"]
    out["cost"] = out["auc"]["fixed"] - out["auc"]["production"]
    out["inflation_ci"] = ci["offline-production"]
    out["cost_ci"] = ci["fixed-production"]
    out["auc_ci"] = {k: ci[k] for k in predictions}
    if detailed:  # how much the choice of resampling unit matters
        two = {k: predictions[k] for k in ("offline", "production")}
        out["interval_by_unit"] = {
            label: bootstrap(y, two, units, n=n_boot, seed=seed,
                             pairs=[("offline", "production")])
            for label, units in (("row", [np.arange(len(y))]), ("user", [user]),
                                 ("user_and_item", [user, item]))}
    return out


def leakage(events, cfg, log=lambda *_: None):
    cut = time_split(events, cfg["train_fraction"])
    y = events["label"].to_numpy()
    user, item = events["user"].to_numpy(), events["item"].to_numpy()
    features = tuple(f for family in config.features_of(cfg).values() for f in family)
    honest = matrix(events, features)
    fixed_cache = {}
    out = {"train_rows": cut, "test_rows": len(y) - cut,
           "test_users": int(len(np.unique(user[cut:]))), "scenarios": {}}
    for s in config.scenarios_of(cfg, int(events["ts"].iloc[cut]), float(y.mean())):
        offline = matrix(events, catalog.changed(features, **dict(s.offline_change)), s.offline)
        serving = honest
        if s.serving_change:
            serving = matrix(events, catalog.changed(features, **dict(s.serving_change)))
        entry = out["scenarios"][s.name] = {"description": s.description}
        for model in cfg["models"]:
            reported, served = fit_predict(cfg, model, offline[:cut], y[:cut], offline[cut:],
                                           serving[cut:])
            key = (model, s.serving_change)
            if key not in fixed_cache:
                fixed_cache[key] = fit_predict(cfg, model, serving[:cut], y[:cut], serving[cut:])[0]
            predictions = {"offline": reported, "production": served, "fixed": fixed_cache[key]}
            save_raw(cfg, f"leakage_{s.name}_{model}", y=y[cut:], user=user[cut:],
                     item=item[cut:], **predictions)
            entry[model] = evaluate(cfg, y[cut:], user[cut:], item[cut:], predictions,
                                    detailed=s.name == "full_table")
            log(f"{s.name} {model} inflation {entry[model]['inflation']:+.4f} "
                f"cost {entry[model]['cost']:+.4f}")
    out["random_split"] = random_split(events, honest, cfg, cut)
    return out


def random_split(events, honest, cfg, cut):
    """Correct features, wrong split: shuffle rows instead of splitting by time."""
    y, user = events["label"].to_numpy(), events["user"].to_numpy()
    shuffled = np.random.default_rng(cfg["seed"]).permutation(len(y))
    train, test = shuffled[:cut], shuffled[cut:]
    interval = lambda t, u, p: bootstrap(t, {"m": p}, [u], cfg["n_boot"], cfg["seed"])["m"]
    out = {}
    for model in cfg["models"]:
        p_random = fit_predict(cfg, model, honest.iloc[train], y[train], honest.iloc[test])[0]
        p_time = fit_predict(cfg, model, honest[:cut], y[:cut], honest[cut:])[0]
        save_raw(cfg, f"random_split_{model}", row=test, y=y[test], user=user[test], p=p_random)
        out[model] = {
            "auc_random_split": roc_auc_score(y[test], p_random),
            "auc_random_split_ci": interval(y[test], user[test], p_random),
            "auc_time_split": roc_auc_score(y[cut:], p_time),
            "auc_time_split_ci": interval(y[cut:], user[cut:], p_time),
        }
    return out


def families(events, cfg, log=lambda *_: None):
    """Per feature family: what it adds when correct, and what it fakes when it alone leaks."""
    cut = time_split(events, cfg["train_fraction"])
    y, user = events["label"].to_numpy(), events["user"].to_numpy()
    groups = config.features_of(cfg)
    features = tuple(f for family in groups.values() for f in family)
    honest = matrix(events, features)
    leaky = matrix(events, features, catalog.Visibility("full"))
    test_y, test_user = y[cut:], user[cut:]
    interval = lambda scores, pair: bootstrap(
        test_y, scores, [test_user], cfg["n_boot"], cfg["seed"], [pair])["-".join(pair)]
    out = {"all": {}, "static_only": {}, "without": {}, "leaking_only": {}}
    full = {}
    static = honest[catalog.STATIC]
    for model in cfg["models"]:
        full[model] = fit_predict(cfg, model, honest[:cut], y[:cut], honest[cut:])[0]
        base = fit_predict(cfg, model, static[:cut], y[:cut], static[cut:])[0]
        out["all"][model] = _scores(test_y, full[model], test_user)
        out["static_only"][model] = _scores(test_y, base, test_user)
    for family, members in groups.items():
        columns = [f.name for f in members]
        fewer = honest.drop(columns=columns)
        mixed = honest.copy()
        mixed[columns] = leaky[columns]
        out["without"][family], out["leaking_only"][family] = {}, {}
        for model in cfg["models"]:
            p = fit_predict(cfg, model, fewer[:cut], y[:cut], fewer[cut:])[0]
            out["without"][family][model] = {
                "auc": roc_auc_score(test_y, p),
                "adds": WeightedAUC(test_y, full[model])() - WeightedAUC(test_y, p)(),
                "adds_ci": interval({"all": full[model], "without": p}, ("all", "without")),
            }
            reported, served = fit_predict(cfg, model, mixed[:cut], y[:cut], mixed[cut:],
                                           honest[cut:])
            save_raw(cfg, f"family_{family}_{model}", y=test_y, user=test_user, without=p,
                     all=full[model], offline=reported, production=served)
            out["leaking_only"][family][model] = {
                "offline": roc_auc_score(test_y, reported),
                "production": roc_auc_score(test_y, served),
                "inflation": roc_auc_score(test_y, reported) - roc_auc_score(test_y, served),
                "inflation_ci": interval({"offline": reported, "production": served},
                                         ("offline", "production")),
            }
            log(f"family {family} {model} adds {out['without'][family][model]['adds']:+.4f} "
                f"leak {out['leaking_only'][family][model]['inflation']:+.4f}")
    return out


def rolling(events, cfg, log=lambda *_: None):
    """The full-table leak at several points in time: train on the past of each cut, test on
    the next `width` of the events. Shows variation that resampling users cannot."""
    y = events["label"].to_numpy()
    features = tuple(f for family in config.features_of(cfg).values() for f in family)
    honest = matrix(events, features)
    leaky = matrix(events, features, catalog.Visibility("full"))
    width = cfg["rolling"]["width"]
    out = []
    for fraction in cfg["rolling"]["fractions"]:
        cut = time_split(events, fraction)
        end = len(y) if fraction + width > 1 - 1e-9 else time_split(events, fraction + width)
        row = {"train_fraction": fraction, "train_rows": cut, "test_rows": end - cut}
        for model in cfg["models"]:
            reported, served = fit_predict(cfg, model, leaky[:cut], y[:cut], leaky[cut:end],
                                           honest[cut:end])
            fixed = fit_predict(cfg, model, honest[:cut], y[:cut], honest[cut:end])[0]
            save_raw(cfg, f"rolling_{int(round(fraction * 100))}_{model}", y=y[cut:end],
                     offline=reported, production=served, fixed=fixed)
            row[model] = {"offline": roc_auc_score(y[cut:end], reported),
                          "production": roc_auc_score(y[cut:end], served),
                          "fixed": roc_auc_score(y[cut:end], fixed)}
        out.append(row)
        log(f"rolling {fraction} done")
    return out


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "machine": platform.machine()}


def commit():
    """The code that produced a result, with "-dirty" if it had uncommitted changes."""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--only", choices=config.JOBS, action="append")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:7.1f}s] {message}", flush=True)

    events = data.from_config(cfg["data"])
    meta = {"dataset": data.describe(cfg["data"]), "rows": len(events), "n_boot": cfg["n_boot"],
            "config": cfg, "commit": commit(), "environment": environment()}
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    jobs = {"leakage": leakage, "families": families, "rolling": rolling}
    for job in args.only or cfg["jobs"]:
        payload = {**meta, "results": jobs[job](events, cfg, log=log)}
        Path(cfg["out"], f"{job}.json").write_text(json.dumps(payload, indent=1) + "\n")
        log(f"wrote {job}.json")


if __name__ == "__main__":
    main()
