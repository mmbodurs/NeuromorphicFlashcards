"""Read local Anki exports without accessing a live collection or revealing IDs."""

from pathlib import Path

import numpy as np
import pandas as pd

from .arena import scores
from .policies import FSRS, ScreenedTrace


def _numbers(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError(f"Expected finite numeric {column}")
    return values


def load_revlog(path, *, unit="ms"):
    """Return normalized events ordered within each (user, card), plus skipped count.

    Native id/cid/ease uses Unix milliseconds. Normalized exports use
    card_id/rating and numeric timestamp (ms or s), or review_th plus
    elapsed_seconds or elapsed_days. The first gap is ignored. Subsequent
    gaps must be nonnegative. Zero ratings and native type 4 are ungraded.
    """
    path = Path(path)
    if unit not in ("ms", "s"):
        raise ValueError("Use ms or s for timestamp")
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, dtype=str)
    elif path.suffix.lower() == ".parquet":
        raw = pd.read_parquet(path, engine="pyarrow")
    else:
        raise ValueError("Expected a .csv or .parquet file")
    native = {"cid", "id", "ease"}.issubset(raw)
    card, grade = ("cid", "ease") if native else ("card_id", "rating")
    if card not in raw or grade not in raw:
        raise ValueError("Expected id/cid/ease or card_id/rating")
    rating = _numbers(raw, grade)
    keep = rating != 0
    if native and "type" in raw:
        keep &= _numbers(raw, "type") != 4
    skipped = int((~keep).sum())
    raw = raw.loc[keep].copy()
    if not rating[keep].isin([1, 2, 3, 4]).all():
        raise ValueError("Expected Anki ratings 1 through 4")
    keys = ["user_id", card] if "user_id" in raw else [card]
    if raw[keys].isna().any().any() or any(raw[k].astype(str).str.strip().eq("").any() for k in keys):
        raise ValueError("Missing user or card identifier")
    ids = raw.groupby(keys, sort=False).ngroup()
    events = pd.DataFrame({"card": ids, "grade": rating[keep].astype(int)})
    absolute = native or "timestamp" in raw
    if absolute:
        order = "id" if native else "timestamp"
    elif "review_th" in raw and ("elapsed_seconds" in raw or "elapsed_days" in raw):
        order = "review_th"
    else:
        raise ValueError("Supply timestamp or review_th with elapsed_seconds or elapsed_days")
    events["order"] = _numbers(raw, order)
    if events.duplicated(["card", "order"]).any():
        raise ValueError("Ambiguous event order for a card")
    events.sort_values(["card", "order"], inplace=True)
    groups = events.groupby("card", sort=False)
    events["round"] = groups.cumcount()
    if absolute:
        scale = 86400000 if native or unit == "ms" else 86400
        days = (events["order"] - groups["order"].transform("first")) / scale
    else:
        key = "elapsed_seconds" if "elapsed_seconds" in raw else "elapsed_days"
        gap = _numbers(raw, key).reindex(events.index).where(events["round"] > 0, 0.)
        if (gap < 0).any():
            raise ValueError("Negative interval after introduction")
        days = gap.groupby(events["card"]).cumsum() / (86400 if key == "elapsed_seconds" else 1)
    if not days.between(0, 2_900_000).all():
        raise ValueError("Review time outside the supported calendar, check timestamp units")
    events["day"] = days
    count = groups["grade"].transform("size")
    holdout = ((count-1)//5).clip(lower=1)
    events["test"] = (events["round"] > 0) & (events["round"] >= count-holdout)
    return events, skipped


def replay(log):
    """Score the last fifth of each card's post-introduction reviews (at least one).

    Both fixed policies see the same observed history. Forecast before revealing
    each answer, then update even on held-out rounds. No workload is inferred.
    """
    events, skipped = log
    n = int(events["test"].sum())
    if not n:
        raise ValueError("No repeat reviews to evaluate")
    size = int(events["card"].nunique())
    policies = (FSRS(size), ScreenedTrace(size))
    predictions = {m.name: [] for m in policies}
    outcomes = []
    for _, block in events.groupby("round", sort=True):
        ids = block["card"].to_numpy(dtype=int)
        now = block["day"].to_numpy(dtype=float)
        grades = block["grade"].to_numpy(dtype=int)
        test = block["test"].to_numpy(dtype=bool)
        if test.any():
            outcomes.append(grades[test] > 1)
            for model in policies:
                predictions[model.name].append(model.predict(ids[test], now[test]))
        for model in policies:
            model.update(ids, now, grades)
    y = np.concatenate(outcomes)
    models = {}
    for name, values in predictions.items():
        loss, rmse = scores(y, np.concatenate(values))
        models[name] = dict(log_loss=loss, rmse=rmse)
    return dict(cards=size, reviews=len(events), skipped=skipped, test_events=n, models=models)
