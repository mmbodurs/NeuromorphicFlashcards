"""Common-history prediction and independent, event-driven workload trials.

All policies receive the same synthetic introductions, learner profiles and
per-card random draws by exposure number. No user database is accessed.
Initial presentations are excluded from both scores and review counts.
"""

from dataclasses import dataclass

import numpy as np

from .policies import POLICIES, TRACE_COMPARISON, DualTrace, SM2


def _observations(outcomes, probabilities):
    y, p = np.asarray(outcomes), np.asarray(probabilities, dtype=float)
    if y.size == 0 or y.shape != p.shape or not np.all(np.isin(y, [0, 1])):
        raise ValueError("Expected matching nonempty binary outcomes and predictions")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return y, p


def scores(outcomes, probabilities):
    """Mean Bernoulli log-loss (nats) and RMSE; only the log is clipped."""
    y, p = _observations(outcomes, probabilities)
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    return (float(-np.mean(y*np.log(clipped) + (1-y)*np.log1p(-clipped))),
            float(np.sqrt(np.mean((p-y)**2))))


def reliability_bins(outcomes, probabilities):
    """Counts and mean predicted/observed recall in occupied 0.1-wide bins.
    Each bin includes its lower endpoint; the last also includes P=1.
    """
    y, p = _observations(outcomes, probabilities)
    indices = np.minimum((10*p).astype(int), 9)
    bins = []
    for index in np.unique(indices):
        mask = indices == index
        bins.append({"lower": float(index/10), "upper": float((index+1)/10),
                     "count": int(mask.sum()), "predicted": float(p[mask].mean()),
                     "observed": float(y[mask].mean())})
    return bins


_RATIO_EDGES = (0.25, 0.5, 1., 2., 4.)


@dataclass(frozen=True)
class SM2Calibration:
    rates: tuple

    def predict(self, ratios):
        """Estimate recall from elapsed days / previous SM-2 interval."""
        return np.take(self.rates, np.searchsorted(_RATIO_EDGES, ratios, side="right"))


def fit_sm2_calibration(ratios, outcomes):
    """Fit fixed-bin recall rates to the initial time block only.
    Each bin has two pseudo-observations centered on the smoothed cohort rate.
    Empty bins therefore return the cohort rate, including for unseen ratios.
    """
    ratios, outcomes = np.asarray(ratios), np.asarray(outcomes)
    if (ratios.shape != outcomes.shape or not ratios.size or not np.isfinite(ratios).all()
            or np.any(ratios < 0) or not np.all(np.isin(outcomes, [0, 1]))):
        raise ValueError("Expected matching nonnegative interval ratios and binary outcomes")
    indices = np.searchsorted(_RATIO_EDGES, ratios.ravel(), side="right")
    counts = np.bincount(indices, minlength=len(_RATIO_EDGES)+1)
    totals = np.bincount(indices, weights=outcomes.ravel(), minlength=len(counts))
    prior = (outcomes.sum()+1) / (outcomes.size+2)
    return SM2Calibration(tuple((totals + 2*prior) / (counts+2)))


def student_probability(elapsed, half_life, lapse):
    """P = (1-lapse)*2^(-elapsed/half_life), with both times in days."""
    return (1-lapse) * np.exp2(-elapsed/half_life)


def daily_sum(start, end, half_life, lapse):
    """Sum expected recall on integer probe days in (start,end], before reviews.
    The exponential curve gives a geometric series; probes never alter memory.
    """
    first = np.floor(start) + 1
    count = np.floor(end) - first + 1
    rate = -np.log(2) / half_life
    return student_probability(first-start, half_life, lapse) * np.expm1(rate*count) / np.expm1(rate)


class Students:
    """Three synthetic profiles with independent item variation and lapse noise.
    Initial half-lives center on 3, 7 or 14 days. A success adds a profile
    gain times (1+elapsed/half_life) days, capped at 365 days; a failure
    retains 60% of the half-life, with the initial half-life as the floor.
    These are simulation assumptions, fixed before scoring.
    """
    probability = staticmethod(student_probability)
    daily_sum = staticmethod(daily_sum)

    def __init__(self, cards, seed, gain_scale=1.0):
        rng = np.random.default_rng(seed)
        group = rng.integers(0, 3, cards)
        self.group = group
        self.initial = np.take([3., 7., 14.], group) * rng.lognormal(0, 0.25, cards)
        self.gain = np.take([2., 4., 8.], group) * gain_scale
        self.lapse = np.take([0.05, 0.025, 0.01], group)
        self.half = self.initial.copy()
        self.last = np.zeros(cards)

    def groups(self):
        """Yield the nonempty, disjoint cohorts in order of initial half-life."""
        for index, name in enumerate(("Short", "Medium", "Long")):
            mask = self.group == index
            if mask.any():
                yield name, mask

    def review(self, ids, now, draw, quality, *, assistance=0.):
        """An optional cue rescues a fraction in [0, 1] of otherwise missed answers."""
        elapsed = now - self.last[ids]
        half = self.half[ids]
        p = self.probability(elapsed, half, self.lapse[ids])
        success = draw < p + (1-p)*assistance
        self.half[ids] = np.where(success, np.minimum(365, half + self.gain[ids]*(1+elapsed/half)),
                                  np.maximum(self.initial[ids], 0.6*half))
        self.last[ids] = now
        return np.where(success, np.select([quality < 0.2, quality < 0.8], [2, 3], default=4), 1)


class PowerStudents(Students):
    """Alternative hypothesis with the same half-life, gains and lapse noise."""

    @staticmethod
    def probability(elapsed, half_life, lapse):
        """P(t) = (1-lapse)/(1+t/h), t >= 0 and h > 0 in days."""
        return (1-lapse) / (1 + elapsed/half_life)

    @classmethod
    def daily_sum(cls, start, end, half_life, lapse):
        """Exact integer-day probes in (start, end], before any review.

        Bound temporary array size even for very long FSRS intervals.
        """
        start, end, half_life, lapse = np.broadcast_arrays(start, end, half_life, lapse)
        first = np.floor(start) + 1
        count = (np.floor(end) - first + 1).astype(int)
        offset = first - start
        total = np.zeros_like(offset)
        maximum = int(np.max(count, initial=0))
        for i in range(0, maximum, 32):
            k = np.arange(i, min(i+32, maximum)).reshape((-1,) + (1,)*count.ndim)
            p = cls.probability(offset+k, half_life, lapse)
            total += np.where(k < count, p, 0.).sum(axis=0)
        return total


def _students(family, cards, seed, gain_scale):
    classes = {"exponential": Students, "power": PowerStudents}
    if family not in classes:
        raise ValueError("Unknown forgetting family")
    return classes[family](cards, seed, gain_scale)


def history(cards, events, seed, policies, gain_scale=1.0, *, family="exponential"):
    """Collect pre-answer predictions and outcomes on one shared calendar."""
    rng = np.random.default_rng([seed, 1])
    ids = np.arange(cards)
    students = _students(family, cards, seed, gain_scale)
    models = [policy(cards) for policy in policies]
    predictions = {m.name: [] for m in models if hasattr(m, "predict")}
    outcomes = []
    sm2 = next((model for model in models if isinstance(model, SM2)), None)
    ratios = []
    now = np.zeros(cards)
    for index in range(events):
        if index:
            elapsed = rng.uniform(0.25, 12)  # Common calendar, independent of all policies
            if sm2 is not None:
                ratios.append(elapsed / sm2.interval)
            now += elapsed
            for model in models:
                if model.name in predictions:
                    predictions[model.name].append(model.predict(ids, now))
            grades = students.review(ids, now, rng.random(cards), rng.random(cards))
            outcomes.append(grades > 1)
        else:
            grades = np.full(cards, 3)
        for model in models:
            model.update(ids, now, grades)
    return students, models, predictions, outcomes, ratios


def _replay(cards, events, seed, policies=POLICIES, gain_scale=1.0, *, family="exponential"):
    students, models, predictions, outcomes, ratios = history(
        cards, events, seed, policies, gain_scale, family=family)

    # Entire time blocks stay together. Defaults give 12/4/4 rounds,
    # including the unscored first presentation in the initial block.
    holdout = max(1, events // 5)
    train = slice(None, -2*holdout)
    calibration = fit_sm2_calibration(ratios[train], outcomes[train]) if ratios else None
    results = {}
    for model in models:
        row = {"model": model.name, "test_events": holdout*cards, "validation_events": holdout*cards}
        if isinstance(model, DualTrace):
            row["parameters"] = model.parameters()
        row.update(log_loss=None, rmse=None, validation_log_loss=None, validation_rmse=None)
        report = row
        forecast = predictions.get(model.name)
        if isinstance(model, SM2):
            report = {"model": "SM-2 + fitted recall", "training_events": len(outcomes[train])*cards}
            row["calibration"] = report
            forecast = calibration.predict(ratios)
        if forecast is not None:
            test_y = np.asarray(outcomes[-holdout:])
            test_p = np.asarray(forecast[-holdout:])
            validation = slice(-2*holdout, -holdout)
            report["validation_log_loss"], report["validation_rmse"] = scores(
                outcomes[validation], forecast[validation])
            report["log_loss"], report["rmse"] = scores(test_y, test_p)
            report["test_bins"] = reliability_bins(test_y, test_p)
            for name, mask in students.groups():
                loss, rmse = scores(test_y[:, mask], test_p[:, mask])
                report.setdefault("profile_errors", {})[name] = {"test_log_loss": loss, "test_rmse": rmse}
        results[model.name] = row
    return results


@dataclass
class _TraceAudit:
    """Count realized intervals by their preceding grade and scheduling boundary."""
    minimum: int = 0
    maximum: int = 0
    short: int = 0
    after_lapse: int = 0
    recalled: int = 0
    forecast: float = 0

    def record(self, model, ids, now, intervals, previous, grades):
        self.minimum += int(np.count_nonzero(intervals == model.params.min_days))
        self.maximum += int(np.count_nonzero(intervals == model.params.max_days))
        self.short += int(np.count_nonzero(now - model.last[ids] < 1 - 1e-12))
        self.after_lapse += int(np.count_nonzero(previous == 1))
        self.recalled += int(np.count_nonzero(grades > 1))
        self.forecast += float(model.predict(ids, now).sum())

    def summary(self, count):
        return {
            "minimum": self.minimum, "maximum": self.maximum,
            "interior": count - self.minimum - self.maximum,
            "under_one_day": self.short, "after_lapse": self.after_lapse,
            "review_recall": self.recalled / count if count else None,
            "mean_forecast": self.forecast / count if count else None,
        }


def _workload(policy, cards, days, seed, *, sessions_per_day=0, gain_scale=1.0, intro_days=0,
              family="exponential"):
    """Review immediately when due (0) or at the next equally spaced session.

    Round the delay up in session units, keeping the calendar on its grid.
    With intro_days > 0 the first days have sessions every half day, then
    cards wait for the first whole day at or after their planned due time.
    Planned limits and realized sub-day reviews are counted separately.
    """
    model = policy(cards)
    students = _students(family, cards, seed, gain_scale)
    rng = np.random.default_rng([seed, 2])
    ids = np.arange(cards)
    now = np.zeros(cards)
    previous = np.full(cards, 3)
    interval = model.update(ids, now, previous)
    audit = _TraceAudit() if isinstance(model, DualTrace) else None
    reviews = np.zeros(cards, dtype=int)
    probe_sum = np.zeros(cards)
    delay_days = 0.
    while ids.size:
        planned = now + interval
        if intro_days:
            due = np.where(planned <= intro_days, np.ceil(2 * planned) / 2, np.ceil(planned))
        elif sessions_per_day:
            slots = np.ceil(interval * sessions_per_day)
            due = (np.rint(now * sessions_per_day) + slots) / sessions_per_day
        else:
            due = planned
        probe_sum[ids] += students.daily_sum(now, np.minimum(due, days), students.half[ids], students.lapse[ids])
        active = due <= days
        delay_days += float(np.maximum(0., due[active] - planned[active]).sum())
        ids, now = ids[active], due[active]
        if ids.size:
            # Draw for the whole cohort so dropping other cards cannot change
            # a given card's draw at its nth review across different schedules.
            grades = students.review(ids, now, rng.random(cards)[ids], rng.random(cards)[ids])
            if audit is not None:
                audit.record(model, ids, now, interval[active], previous[active], grades)
                previous = grades
            interval = model.update(ids, now, grades)
            reviews[ids] += 1
    retention = float(probe_sum.mean() / days)
    below_target = probe_sum / days < 0.9
    profiles = [{"profile": name, "cards": int(mask.sum()), "reviews": int(reviews[mask].sum()),
                 "cards_below_target": int(below_target[mask].sum()),
                 "retention": float(probe_sum[mask].mean()/days)} for name, mask in students.groups()]
    total = int(reviews.sum())
    result = {"reviews": total, "reviews_per_card": float(reviews.mean()),
              "cards_below_target": int(below_target.sum()),
              "mean_delay_hours": 24 * delay_days / total if total else None,
              "retention": retention, "met_target": retention >= 0.9, "profiles": profiles}
    if audit is not None:
        result["intervals"] = audit.summary(total)
    return result


def validate_study_conditions(days, sessions_per_day, gain_scale, intro_days):
    """Validate attendance and learning settings shared by both trial types."""
    if type(sessions_per_day) is not int or not 0 <= sessions_per_day <= 1440:
        raise ValueError("Sessions per day must be an integer from 0 to 1440")
    if type(intro_days) is not int or not 0 <= intro_days <= days or (intro_days and sessions_per_day != 1):
        raise ValueError("Intro days require one session per day and must fit within the trial")
    if not np.isfinite(gain_scale) or gain_scale <= 0:
        raise ValueError("Gain scale must be positive and finite")


def evaluate(cards=1000, events=20, days=180, seed=421, *, compare_traces=False,
             sessions_per_day=0, gain_scale=1.0, intro_days=0, family="exponential"):
    """Return chronological holdout metrics and free-running daily probe results.
    Events >= 5, cards and days >= 1, seed >= 0; all counts are integers.
    sessions_per_day=0 follows due times, 1..1440 models regular attendance.
    For one session per day, intro_days in [0, days] adds a midday session
    on those initial days. Attendance only affects the workload trial.
    Positive gain_scale multiplies success gains for all profiles in both trials.
    """
    for value, minimum in [(cards, 1), (events, 5), (days, 1), (seed, 0)]:
        if type(value) is not int or value < minimum:
            raise ValueError("Invalid trial size or seed")
    validate_study_conditions(days, sessions_per_day, gain_scale, intro_days)
    policies = TRACE_COMPARISON if compare_traces else POLICIES
    rows = _replay(cards, events, seed, policies, gain_scale, family=family)
    for policy in policies:
        row = rows[policy.name]
        row.update(_workload(policy, cards, days, seed, sessions_per_day=sessions_per_day,
                               gain_scale=gain_scale, intro_days=intro_days, family=family))
        errors = row.get("calibration", row).pop("profile_errors", {})
        for profile in row["profiles"]:
            profile.update(errors.get(profile["profile"], {"test_log_loss": None, "test_rmse": None}))
    return list(rows.values())
