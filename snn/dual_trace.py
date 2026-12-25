"""Experimental direct-review model. Scalars and broadcastable arrays use days.

Stored weights and voltage are post-event values. Each call returns new values.
The LIF readout records evoked activity; only the two traces predict recall.
Optional slow_days sets one decay constant per card in days, held fixed until
the next event. It must be finite and strictly greater than tau_fast.
"""

from dataclasses import dataclass, astuple
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Parameters:
    """Positive time constants in days, with tau_fast < tau_slow.
    Mixing and threshold are in [0,1], learning rates in (0,1], retained
    fraction and target in (0,1), gain > 0, and 0 < min_days < max_days.
    """

    tau_fast: float = 1
    tau_slow: float = 30
    tau_mem: float = 1
    alpha: float = 0.4
    threshold: float = 0.3
    gain: float = 10
    eta_fast: float = 0.9
    eta_slow: float = 0.35
    retained: float = 0.5
    target: float = 0.90
    min_days: float = 1 / 6
    max_days: float = 30

    def __post_init__(self):
        if not all(np.isfinite(astuple(self))):
            raise ValueError("Parameters must be finite")
        if not (0 < self.tau_fast < self.tau_slow and self.tau_mem > 0):
            raise ValueError("Invalid decay time constants")
        if not (0 <= self.alpha <= 1 and 0 <= self.threshold <= 1 and self.gain > 0):
            raise ValueError("Invalid readout parameters")
        if not (0 < self.eta_fast <= 1 and 0 < self.eta_slow <= 1 and 0 < self.retained < 1):
            raise ValueError("Invalid learning parameters")
        if not (0 < self.target < 1 and 0 < self.min_days < self.max_days):
            raise ValueError("Invalid scheduling parameters")


DEFAULT = Parameters()


class Review(NamedTuple):
    probability: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    peak: np.ndarray
    fired: np.ndarray
    voltage: np.ndarray


def _bounded(values, name, maximum=1):
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= maximum)):
        raise ValueError(f"Invalid {name}")
    return values


def _drive(fast, slow, p):
    return p.alpha * fast + (1 - p.alpha) * slow


def _decay(values, days, tau):
    with np.errstate(over="ignore", under="ignore"):
        return values * np.exp(-days / tau)


def _readout(fast, slow, p):
    logits = p.gain * (_drive(fast, slow, p) - p.threshold)
    return np.exp(-np.logaddexp(0, -logits))


def _slow_tau(p, slow_days):
    if slow_days is None:
        return p.tau_slow
    tau = np.asarray(slow_days, dtype=float)
    if not np.all(np.isfinite(tau) & (tau > p.tau_fast)):
        raise ValueError("Slow decay must be finite and longer than fast decay")
    return tau


def _traces(fast, slow, days, p, slow_days):
    days = _bounded(days, "elapsed days", np.inf)
    return (_decay(_bounded(fast, "fast trace"), days, p.tau_fast),
            _decay(_bounded(slow, "slow trace"), days, _slow_tau(p, slow_days)))


def predict(fast, slow, days, p=DEFAULT, *, slow_days=None):
    """Return sigmoid(gain*(alpha*F+(1-alpha)*S-threshold)) before a review.
    F=f*exp(-days/tau_fast), S=s*exp(-days/tau_slow); days >= 0.
    """
    return _readout(*_traces(fast, slow, days, p, slow_days), p)


def advance(fast, slow, voltage, days, rating, p=DEFAULT, *, slow_days=None):
    """Apply one direct event per card, preserving order in successive calls.

    Given decayed F,S and pre-answer probability P, grades 2..4 add
    eta_fast*(1-F) and eta_slow*(1-P)*(1-S). Grade 1 returns (0,retained*S).
    A unit presentation impulse gives peak = V*exp(-days/tau_mem) + drive.
    At peak >= 1, the LIF voltage resets to zero. V and weights are normalized.
    Use elapsed days = 0 at introduction or (now_seconds-last_seconds)/86400.
    """
    rating = np.asarray(rating)
    if rating.dtype.kind not in "iu" or not np.all((rating >= 1) & (rating <= 4)):
        raise ValueError("Expected integer grades 1 through 4")
    fast, slow = _traces(fast, slow, days, p, slow_days)
    fast, slow, voltage, days, rating = np.broadcast_arrays(
        fast, slow, _bounded(voltage, "voltage"), days, rating)
    probability = _readout(fast, slow, p)
    peak = _decay(voltage, days, p.tau_mem) + _drive(fast, slow, p)
    fired = peak >= 1
    success = rating > 1
    return Review(probability,
                  np.where(success, fast + p.eta_fast * (1-fast), 0),
                  np.where(success, slow + p.eta_slow * (1-probability) * (1-slow),
                           p.retained * slow),
                  peak, fired, np.where(fired, 0, peak))


def schedule(fast, slow, p=DEFAULT, *, slow_days=None):
    """Solve logit(P(days)) = logit(target) within the configured day bounds.
    Return (days, reason). Unreachable targets select the nearest boundary.
    Interior roots use bisection with an absolute bracket width <= 1e-8 days.
    """
    fast, slow, tau = np.broadcast_arrays(
        _bounded(fast, "fast trace"), _bounded(slow, "slow trace"), _slow_tau(p, slow_days))
    target = np.log(p.target) - np.log1p(-p.target)

    def above(days):
        drive = _drive(_decay(fast, days, p.tau_fast), _decay(slow, days, tau), p)
        return p.gain * (drive - p.threshold) - target

    low = np.full(fast.shape, p.min_days, dtype=float)
    high = np.full(fast.shape, p.max_days, dtype=float)
    minimum = above(low) <= 0
    maximum = ~minimum & (above(high) >= 0)
    high = np.where(minimum, low, high)
    low = np.where(maximum, high, low)
    for _ in range(1100):
        width = high - low
        mid = low + width / 2
        if np.all(width <= 1e-8):
            return mid, np.where(minimum, "minimum", np.where(maximum, "maximum", "target"))
        if np.any((width > 1e-8) & ((mid == low) | (mid == high))):
            break
        later = above(mid) > 0
        low, high = np.where(later, mid, low), np.where(later, high, mid)
    raise ArithmeticError("Interval could not be resolved to 1e-8 days")
