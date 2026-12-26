"""Compare two-trace parameters without access to learner attributes.

Use common screening seeds, then repeat the selected setting on fresh seeds.
A condition pairs daily study sessions (0 = exact due time) with the learning
gain multiplier. Every pair carries equal weight in the objective.
"""

from dataclasses import dataclass
from itertools import product

from snn.dual_trace import Parameters
from .arena import _workload, validate_study_conditions
from .policies import AdaptiveTrace


conditions = ((0, 1.), (2, 1.), (1, 1.), (0, 0.75), (1, 0.75))


@dataclass(frozen=True)
class Candidate:
    start_days: float
    growth: float
    shrink: float
    ceiling_days: float
    eta_slow: float
    alpha: float
    retained: float

    def build(self, cards):
        params = Parameters(tau_slow=self.start_days, eta_slow=self.eta_slow,
                            alpha=self.alpha, retained=self.retained)
        return AdaptiveTrace(cards, params, growth=self.growth, shrink=self.shrink,
                             ceiling_days=self.ceiling_days)


def candidates():
    """Finite factorial grid. Both time constants use days. Target stays at 90%."""
    for settings in product((20, 40, 60, 100), (0.04, 0.06, 0.09, 0.12),
                            (0.3, 0.5, 0.8), (180, 300, 450), (0.45, 0.55, 0.65),
                            (0.15, 0.20, 0.25), (0.4, 0.6, 0.75)):
        yield Candidate(*settings)


def _summary(rows):
    return {
        "runs": len(rows),
        "mean_reviews": sum(row["reviews_per_card"] for row in rows) / len(rows),
        "min_retention": min(row["retention"] for row in rows),
        "min_profile": min(p["retention"] for row in rows for p in row["profiles"]),
    }


def evaluate_candidate(candidate, seeds, cards=1000, days=180, *,
                       sessions_per_day=None, gain_scale=None, intro_days=0):
    """Return the condition means and the worst observed cohort mean.

    Each run gets equal weight. Within a profile, pool card counts across
    seeds so a small group contributes in proportion to its size. Supplying
    attendance or gain selects a single trial instead of the five defaults.
    Its omitted settings default to immediate reviews and unit learning gain.
    Intro days add a second session to a once-daily schedule.
    """
    seeds = list(seeds)
    if cards < 1 or days < 1:
        raise ValueError("Use at least one card and one day")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Use distinct nonnegative seeds")
    trials = conditions
    if sessions_per_day is not None or gain_scale is not None or intro_days:
        sessions = 0 if sessions_per_day is None else sessions_per_day
        scale = 1. if gain_scale is None else gain_scale
        validate_study_conditions(days, sessions, scale, intro_days)
        trials = ((sessions, scale),)
    parameters = candidate.build(1).parameters()
    groups = []
    all_rows = []
    for sessions, scale in trials:
        rows = [_workload(candidate.build, cards, days, seed,
                          sessions_per_day=sessions, gain_scale=scale, intro_days=intro_days) for seed in seeds]
        all_rows.extend(rows)
        profiles = {}
        for row in rows:
            for profile in row["profiles"]:
                totals = profiles.setdefault(profile["profile"],
                                             dict(cards=0, reviews=0, recall=0., cards_below_target=0))
                totals["cards"] += profile["cards"]
                totals["cards_below_target"] += profile["cards_below_target"]
                totals["reviews"] += profile["reviews"]
                totals["recall"] += profile["cards"] * profile["retention"]
        for totals in profiles.values():
            totals["retention"] = totals.pop("recall") / totals["cards"]
            totals["reviews_per_card"] = totals["reviews"] / totals["cards"]
        groups.append(dict(_summary(rows), sessions_per_day=sessions, gain_scale=scale, intro_days=intro_days,
                           mean_retention=sum(r["retention"] for r in rows) / len(rows),
                           cards_below_target=sum(r["cards_below_target"] for r in rows),
                           profiles=profiles))
    return dict(cards=cards, days=days, seeds=seeds, parameters=parameters,
                summary=_summary(all_rows), conditions=groups)


def assess(candidate, seeds, cards=1000, days=180):
    """Rankable summary of one setting on a shared set of seeds."""
    return evaluate_candidate(candidate, seeds, cards, days)["summary"]


def rank(result):
    """Prefer feasible settings, then minimize the equal-weight mean review count."""
    return (result["min_profile"] < 0.90, result["mean_reviews"], -result["min_profile"])
