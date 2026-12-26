"""Independent logistic readout calibration for the screened two-trace model."""

from dataclasses import asdict, dataclass, replace
from functools import partial

import numpy as np

from .arena import _observations, _workload, history, scores
from .policies import ScreenedTrace


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


@dataclass(frozen=True)
class Logistic:
    """P' = sigmoid(slope * logit(P) + intercept). Positive slope preserves order."""
    slope: float
    intercept: float

    def __post_init__(self):
        if not (0 < self.slope < np.inf and np.isfinite(self.intercept)):
            raise ValueError("Expected a positive slope and a finite offset")

    def __call__(self, p):
        return _sigmoid(self.slope * _logit(p) + self.intercept)

    def inverse(self, target):
        if not 0 < target < 1:
            raise ValueError("Target must be inside (0, 1)")
        return float(_sigmoid((_logit(target) - self.intercept) / self.slope))


def fit(probabilities, outcomes):
    """Fit regularized binary cross-entropy on validation examples only.

    Newton steps with backtracking and a positive slope floor. The small
    penalty towards identity keeps the Hessian invertible for constant inputs.
    """
    y, p = _observations(outcomes, probabilities)
    if np.unique(y).size != 2:
        raise ValueError("Need both recall and lapse examples")
    y = y.ravel()
    x = np.column_stack((_logit(p.ravel()), np.ones(y.size)))
    identity = np.array([1., 0.])
    penalty = 1e-4

    def loss(b):
        z = x @ b
        return np.mean(np.logaddexp(0, z) - y*z) + penalty*np.sum((b-identity)**2)/2

    b = identity.copy()
    for _ in range(40):
        q = _sigmoid(x @ b)
        grad = x.T @ (q-y) / y.size + penalty*(b-identity)
        hess = (x.T * (q*(1-q))) @ x / y.size + penalty*np.eye(2)
        step = np.linalg.solve(hess, grad)
        previous = loss(b)
        for _ in range(24):
            candidate = b - step
            candidate[0] = max(candidate[0], 1e-4)
            if loss(candidate) <= previous:
                break
            step *= .5
        else:
            break
        change = np.max(np.abs(candidate-b))
        b = candidate
        if change < 1e-9:
            break
    return Logistic(*map(float, b))


class CalibratedTrace(ScreenedTrace):
    """Invert the calibrated target for scheduling, leaving plasticity unchanged."""
    name = "Calibrated screened"

    def __init__(self, cards, mapping, target=.90):
        super().__init__(cards)
        self.mapping = mapping
        self.params = replace(self.params, target=mapping.inverse(target))

    def predict(self, ids, now):
        return self.mapping(super().predict(ids, now))


def frontier(rows):
    """Non-dominated operating points: fewer reviews, higher worst profile."""
    result = []
    for row in sorted(rows, key=lambda r: (r["reviews_per_card"], -r["min_profile"])):
        if not result or row["min_profile"] > result[-1]["min_profile"]:
            result.append(row)
    return result


def _sample(cards, seed):
    _, _, predictions, outcomes, _ = history(cards, 20, seed, [ScreenedTrace])
    return np.asarray(predictions[ScreenedTrace.name][-4:]), np.asarray(outcomes[-4:])


def compare(validation_seeds, test_seeds, *, cards=1000, days=180):
    """Hold out whole seeds. Score the last four common rounds on each seed.

    Each threshold uses the same fixed forecasts but its own free-running
    calendar. Min profile is the smallest daily group mean across all seeds.
    """
    validation, test = list(validation_seeds), list(test_seeds)
    seeds = validation + test
    if (not validation or not test or len(set(seeds)) != len(seeds) or
            min(seeds) < 0 or min(cards, days) < 1):
        raise ValueError("Require positive sizes and distinct, nonnegative validation and test seeds")
    p, y = zip(*(_sample(cards, seed) for seed in validation))
    mapping = fit(p, y)
    samples = [_sample(cards, seed) for seed in test]

    def metrics(transform):
        predictions = [transform(p) for p, _ in samples]
        errors = [scores(y, q) for q, (_, y) in zip(predictions, samples)]
        loss, rmse = np.mean(errors, axis=0)
        return dict(log_loss=float(loss), rmse=float(rmse), mean_prediction=float(np.mean(predictions)))

    def point(policy, target, errors):
        runs = [_workload(policy, cards, days, seed) for seed in test]
        return dict(errors, target=target,
                    reviews_per_card=float(np.mean([r["reviews_per_card"] for r in runs])),
                    retention=float(np.mean([r["retention"] for r in runs])),
                    min_profile=min(g["retention"] for r in runs for g in r["profiles"]))

    before = point(ScreenedTrace, .90, metrics(lambda p: p))
    calibrated = metrics(mapping)
    curve = [point(partial(CalibratedTrace, mapping=mapping, target=t), t, calibrated)
             for t in (.85, .875, .90, .925, .95)]
    return dict(fit=asdict(mapping), validation_seeds=validation, test_seeds=test,
                cards=cards, days=days, observed=float(np.mean([y for _, y in samples])),
                before=before, after=next(row for row in curve if row["target"] == .90),
                curve=curve, pareto=frontier(curve))
