"""MovieLens-1M as an event table. The data is not part of this repository."""
from pathlib import Path

import pandas as pd

from . import synthetic

ROOT = Path("data/ml-1m")


def load(root=ROOT):
    """One row per rating, in time order, with the static attributes of its user and movie."""
    def read(name, columns):
        return pd.read_csv(Path(root) / name, sep="::", engine="python", names=columns,
                           encoding="latin-1")

    events = read("ratings.dat", ["user", "item", "rating", "ts"])
    users = read("users.dat", ["user", "gender", "age", "occupation", "zip"])
    movies = read("movies.dat", ["item", "title", "genres"])
    users["gender"] = (users["gender"] == "F").astype(int)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(int)
    movies["genres"] = movies["genres"].str.split("|").map(tuple)
    events = events.merge(users[["user", "gender", "age"]], on="user", how="left")
    events = events.merge(movies[["item", "year", "genres"]], on="item", how="left")
    events["label"] = (events["rating"] >= 4).astype(int)
    return events.sort_values(["ts", "user", "item"], kind="stable").reset_index(drop=True)


def from_config(spec):
    """Datasets a config can name. To add one, return a time-ordered frame with integer `ts`,
    `user`, `item`, `label`, the columns in catalog.STATIC and a tuple column `genres`."""
    spec = dict(spec)
    name = spec.pop("name")
    if name == "movielens":
        return load(**spec)
    if name == "synthetic":
        return synthetic.events(spec.pop("events"), **spec)
    raise ValueError(f"unknown dataset {name!r}")


def describe(spec):
    return {"movielens": "MovieLens-1M", "synthetic": "synthetic"}[spec["name"]]
