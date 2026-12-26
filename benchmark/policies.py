"""Batch adapters. Times and returned intervals are in days from EPOCH."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import numpy as np
from fsrs import Card, Rating, Scheduler

from snn.dual_trace import DEFAULT, Parameters, advance, predict, schedule
from snn.neuron import INTERVAL_SCALE, MIN_INTERVAL_HOURS
from snn.stdp import STDPConfig, stdp_delta_w, weight_after_delta

EPOCH = datetime(2020, 1, 1, tzinfo=timezone.utc)


class DualTrace:
    name = "Dual trace"

    def __init__(self, cards, params=DEFAULT):
        self.params = params
        self.fast, self.slow, self.voltage, self.last = np.zeros((4, cards))
        self.slow_days = np.full(cards, params.tau_slow, dtype=float)
        self.introduced = np.zeros(cards, dtype=bool)

    def parameters(self):
        return asdict(self.params)

    def predict(self, ids, now):
        return predict(self.fast[ids], self.slow[ids], now-self.last[ids],
                       self.params, slow_days=self.slow_days[ids])

    def _next_tau(self, tau, elapsed, grades):
        return tau

    def update(self, ids, now, grades):
        interval, _ = self.review(ids, now, grades)
        return interval

    def review(self, ids, now, grades):
        """Return both planned delays in days and the full LIF response for plotting."""
        result = self.observe(ids, now, grades)
        interval, _ = schedule(result.fast, result.slow, self.params, slow_days=self.slow_days[ids])
        return interval, result

    def observe(self, ids, now, grades):
        """Apply ordered answers without solving for an unused continuous due time."""
        elapsed = now - self.last[ids]
        tau = self.slow_days[ids]
        result = advance(self.fast[ids], self.slow[ids], self.voltage[ids],
                         elapsed, grades, self.params, slow_days=tau)
        spacing = np.where(self.introduced[ids], elapsed, 0.)
        next_tau = self._next_tau(tau, spacing, np.asarray(grades))
        self.fast[ids], self.slow[ids] = result.fast, result.slow
        self.voltage[ids], self.last[ids] = result.voltage, now
        self.slow_days[ids] = next_tau
        self.introduced[ids] = True
        return result


class ConsolidatedTrace(DualTrace):
    """Experimental fixed parameters selected on synthetic seeds 61 through 65.

    Retain the same 90% target and 4-hour to 30-day search window.
    Give the slow trace 80% of the readout and a 225-day time constant.
    """
    name = "Consolidated"

    def __init__(self, cards):
        super().__init__(cards, Parameters(tau_slow=225, alpha=0.2, eta_slow=0.55, retained=0.75))


class AdaptiveTrace(DualTrace):
    """Vary slow decay by past answers, with the same 90% probability target.

    For elapsed days d >= 0, a success multiplies tau by
    1 + growth * min(d / tau_fast, 1). A lapse multiplies tau by shrink.
    Bound tau between its initial value and ceiling_days. Growth is positive
    and shrink is in (0,1). No learner attributes enter the update.
    """
    name = "Adaptive trace"
    growth = 0.06
    shrink = 0.8
    ceiling_days = 300
    initial = Parameters(tau_slow=100, alpha=0.2, eta_slow=0.55, retained=0.75)

    def __init__(self, cards, params=initial, *, growth=growth, shrink=shrink,
                 ceiling_days=ceiling_days):
        if not (0 < growth < np.inf and 0 < shrink < 1 and params.tau_slow < ceiling_days < np.inf):
            raise ValueError("Invalid adaptation parameters")
        super().__init__(cards, params)
        self.growth = growth
        self.shrink = shrink
        self.ceiling_days = ceiling_days

    def parameters(self):
        return dict(super().parameters(), growth=self.growth, shrink=self.shrink,
                    ceiling_days=self.ceiling_days)

    def _next_tau(self, tau, elapsed, grades):
        spacing = np.minimum(elapsed / self.params.tau_fast, 1)
        factor = np.where(grades > 1, 1 + self.growth * spacing, self.shrink)
        return np.clip(tau * factor, self.params.tau_slow, self.ceiling_days)


class ScreenedTrace(AdaptiveTrace):
    """Fixed winner of the five-condition synthetic screen (seeds 101–105).

    Rank by mean reviews with a 90.2% minimum profile mean during selection.
    The scheduling target itself stays at 90%.
    """
    name = "Screened trace"

    def __init__(self, cards):
        params = Parameters(tau_slow=20, eta_slow=0.55, alpha=0.15, retained=0.4)
        super().__init__(cards, params, growth=0.09, shrink=0.5, ceiling_days=300)


class SM2:
    """SM-2 inter-day schedule. Grades 1..4 map to quality 0,3,4,5.
    Intervals (days) are 1, 6, then ceil(previous * ease); q<3 restarts
    the sequence. Same-session drills are disabled across all policies.
    """
    name = "SM-2"

    def __init__(self, cards):
        self.ease = np.full(cards, 2.5)
        self.interval = np.ones(cards)
        self.streak = np.zeros(cards, dtype=int)

    def update(self, ids, now, grades):
        quality = np.take([0, 3, 4, 5], np.asarray(grades) - 1)
        streak = np.where(quality >= 3, self.streak[ids] + 1, 0)
        interval = np.select([streak <= 1, streak == 2], [1, 6],
                             default=np.ceil(self.interval[ids] * self.ease[ids]))
        penalty = 5 - quality
        self.ease[ids] = np.maximum(1.3, self.ease[ids] + 0.1 - penalty*(0.08 + penalty*0.02))
        self.streak[ids], self.interval[ids] = streak, interval
        return interval


class FSRS:
    """Official Py-FSRS 6.3.0, target 90%, deterministic inter-day scheduling."""
    name = "FSRS 6.3.0"

    def __init__(self, cards):
        self.scheduler = Scheduler(enable_fuzzing=False, learning_steps=(), relearning_steps=())
        self.cards = [Card(card_id=i+1, due=EPOCH) for i in range(cards)]

    def predict(self, ids, now):
        return np.array([self.scheduler.get_card_retrievability(
            self.cards[i], EPOCH + timedelta(days=float(t))) for i, t in zip(ids, now)])

    def update(self, ids, now, grades):
        intervals = np.empty(len(ids))
        for j, (i, t, grade) in enumerate(zip(ids, now, grades)):
            stamp = EPOCH + timedelta(days=float(t))
            card, _ = self.scheduler.review_card(self.cards[i], Rating(grade), stamp)
            self.cards[i] = card
            intervals[j] = (card.due - stamp).total_seconds() / 86400
        return intervals


class Legacy:
    """Direct reviews reset V every time, so only the weight affects intervals."""
    name = "Legacy SNN"

    def __init__(self, cards):
        self.weight = np.full(cards, 0.05)
        self.config = STDPConfig()
        self.deltas = [stdp_delta_w(r, self.config) for r in range(1, 5)]

    def update(self, ids, now, grades):
        grades = np.asarray(grades)
        if grades.dtype.kind not in "iu" or not np.all((grades >= 1) & (grades <= 4)):
            raise ValueError("Expected integer grades 1 through 4")
        weight = self.weight[ids]
        for grade, delta in enumerate(self.deltas, start=1):
            mask = grades == grade
            weight[mask] = weight_after_delta(weight[mask], delta, self.config)
        weight = np.clip(weight, self.config.w_min, self.config.w_max)
        self.weight[ids] = weight
        return MIN_INTERVAL_HOURS * np.exp(weight * INTERVAL_SCALE) / 24


POLICIES = (DualTrace, SM2, FSRS, Legacy)
TRACE_COMPARISON = (*POLICIES, ConsolidatedTrace, AdaptiveTrace, ScreenedTrace)
