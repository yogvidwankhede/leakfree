"""An experiment is a JSON file. Missing keys take the defaults; unknown ones are errors."""
import copy
import json
from pathlib import Path

from . import catalog
from .features import Visibility

JOBS = ("leakage", "families", "rolling")
MODEL_TYPES = ("logistic", "hist_gradient_boosting")

DEFAULTS = {
    "data": {"name": "movielens"},
    "seed": 0,  # bootstrap draws, model fitting and the random split
    "train_fraction": 0.8,
    "n_boot": 1000,
    "models": {
        "logistic": {"type": "logistic", "params": {"max_iter": 1000}},
        "boosted_trees": {"type": "hist_gradient_boosting", "params": {"max_iter": 200}},
    },
    "jobs": list(JOBS),
    # names from catalog.SCENARIOS, or {"name", "description", "offline": {upper, drop_self},
    # "offline_features": {...}, "serving": {...}} where the last two override Feature fields
    "scenarios": None,
    "feature_families": None,  # names from catalog.FAMILIES; None means all
    "rolling": {"fractions": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "width": 0.1},
    "out": "results",
    "predictions_dir": None,  # where to keep per-row predictions (not committed)
}


def make(overrides=None):
    overrides = overrides or {}
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = copy.deepcopy({**DEFAULTS, **overrides})
    bad = [j for j in cfg["jobs"] if j not in JOBS]
    bad += [m["type"] for m in cfg["models"].values() if m["type"] not in MODEL_TYPES]
    bad += [f for f in cfg["feature_families"] or () if f not in catalog.FAMILIES]
    known = {s.name for s in catalog.SCENARIOS}
    bad += [s for s in cfg["scenarios"] or () if isinstance(s, str) and s not in known]
    if bad:
        raise ValueError(f"unknown names in config: {bad}")
    return cfg


def load(path):
    return make(json.loads(Path(path).read_text()))


def features_of(cfg):
    names = cfg["feature_families"] or list(catalog.FAMILIES)
    return {name: catalog.FAMILIES[name] for name in names}


def scenarios_of(cfg, cutoff, label_rate):
    by_name = {s.name: s for s in catalog.scenarios(cutoff, label_rate)}
    if cfg["scenarios"] is None:
        return tuple(by_name.values())
    out = []
    for spec in cfg["scenarios"]:
        if isinstance(spec, str):
            out.append(by_name[spec])
            continue
        offline = dict(spec.get("offline", {}))
        if offline.get("upper") == "cutoff":
            offline.setdefault("cutoff", cutoff)
        out.append(catalog.Scenario(
            spec["name"], spec.get("description", spec["name"]), Visibility(**offline),
            tuple(spec.get("offline_features", {}).items()),
            tuple(spec.get("serving", {}).items())))
    return tuple(out)
