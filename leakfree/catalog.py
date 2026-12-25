"""The features of the MovieLens model, and the ways of getting them wrong that we measure."""
from dataclasses import dataclass, replace

from .features import DAY, POINT_IN_TIME, Feature, Visibility

HOUR = 3600

FAMILIES = {
    # how much history there is
    "volume": (
        Feature("u_count", ("user",), "count"),
        Feature("i_count", ("item",), "count"),
    ),
    # smoothed target rates over all history
    "rate": (
        Feature("u_rate", ("user",), "mean"),
        Feature("i_rate", ("item",), "mean"),
        Feature("global_rate", (), "mean", prior_weight=100.0),
    ),
    # what happened lately
    "window": (
        Feature("i_count_1d", ("item",), "count", window=DAY),
        Feature("i_count_30d", ("item",), "count", window=30 * DAY),
        Feature("i_rate_30d", ("item",), "mean", window=30 * DAY),
        Feature("u_count_1h", ("user",), "count", window=HOUR),
        Feature("u_rate_1h", ("user",), "mean", window=HOUR),
    ),
    "recency": (
        Feature("u_recency", ("user",), "recency"),
        Feature("i_recency", ("item",), "recency"),
        Feature("u_age", ("user",), "age"),
        Feature("i_age", ("item",), "age"),
    ),
    "decay": (
        Feature("i_heat_7d", ("item",), "decayed_count", half_life=7 * DAY),
        Feature("i_rate_decay_30d", ("item",), "decayed_mean", half_life=30 * DAY),
        Feature("u_rate_decay_1h", ("user",), "decayed_mean", half_life=HOUR),
    ),
    "sequence": (
        Feature("u_last5", ("user",), "last_n_mean", n=5, prior_weight=2.0),
        Feature("u_last20", ("user",), "last_n_mean", n=20),
    ),
    # crosses of the user with the movie's genres, and of the movie with the user's segment
    "cross": (
        Feature("ug_rate", ("user", "genres"), "mean", explode="genres", prior_weight=5.0),
        Feature("ug_count", ("user", "genres"), "count", explode="genres"),
        Feature("i_gender_rate", ("item", "gender"), "mean"),
        Feature("i_age_rate", ("item", "age"), "mean"),
    ),
}

STATIC = ["year", "gender", "age"]  # attributes known at request time; they cannot leak
ALL_FEATURES = tuple(f for family in FAMILIES.values() for f in family)


def changed(features, **fields):
    return tuple(replace(f, **fields) for f in features)


@dataclass(frozen=True)
class Scenario:
    """A way of building training data that disagrees with what production can serve.

    `offline` is how features are computed for training and offline evaluation; `serving`
    is what the deployed model receives. For a leak, serving is the correct computation.
    For a pipeline effect, offline is what a tidy batch job computes and serving is what
    the real system can actually deliver.
    """

    name: str
    description: str
    offline: Visibility = POINT_IN_TIME
    offline_change: tuple = ()  # (field, value) pairs applied to every feature
    serving_change: tuple = ()


def _scenarios(cutoff=0, label_rate=0.5):
    return (
        Scenario("own_row_and_ties", "history includes ts <= t: own label and same-second rows",
                 Visibility("inclusive")),
        Scenario("ties_only", "same-second rows visible, own row excluded",
                 Visibility("inclusive", drop_self=True)),
        Scenario("same_day", "daily partition joined on the same day", Visibility("day")),
        Scenario("same_day_no_self", "same-day join, own row excluded",
                 Visibility("day", drop_self=True)),
        Scenario("full_table", "aggregate over the whole table", Visibility("full")),
        Scenario("leave_one_out", "whole table except the row itself",
                 Visibility("full", drop_self=True)),
        Scenario("train_snapshot", "one aggregate table from the training period joined to all rows",
                 Visibility("cutoff", cutoff=cutoff)),
        Scenario("fitted_prior", "correct history, smoothing prior fitted on all labels",
                 offline_change=(("prior", label_rate),)),
        Scenario("daily_refresh", "trained on up-to-the-second values, served from a daily batch",
                 serving_change=(("snapshot", DAY),)),
        Scenario("label_delay_1d", "trained as if labels were instant; they arrive a day later",
                 serving_change=(("delay", DAY),)),
        Scenario("label_delay_7d", "trained as if labels were instant; they arrive a week later",
                 serving_change=(("delay", 7 * DAY),)),
    )


SCENARIOS = _scenarios()


def scenarios(cutoff, label_rate):
    return _scenarios(cutoff, label_rate)
