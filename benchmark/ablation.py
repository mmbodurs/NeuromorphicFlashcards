"""Prerequisite ablation on a two-layer directed graph, independent of the UI.

Every day the source cards are studied six hours before the target session.
Compare fixed-calendar predictive accuracy separately from daily scheduling.
Neither policy sees the synthetic learner's memory state or transfer strength.
"""

import numpy as np

from .arena import Students, scores
from .policies import ScreenedTrace


def link_graph(cards, seed):
    """Three distinct sources per target, each source has three outgoing edges.

    Targets and sources occupy separate layers, both indexed from zero.
    Rolling target rows by half a layer gives disjoint placebo edges for n >= 6.
    """
    if cards < 6:
        raise ValueError("Need at least six target cards")
    order = np.random.default_rng([seed, 10]).permutation(cards)
    return np.column_stack([np.roll(order, i) for i in range(3)])


def input_step(previous, grades):
    """One day of leak then simultaneous inputs, each 0.3 * grade/4.

    Zero means no source visit. Sum before testing the unit threshold.
    A spike resets the separate lateral membrane, never the direct traces.
    """
    peak = previous*np.exp(-1.) + .075*grades.sum(axis=1)
    spikes = peak >= 1.
    return np.where(spikes, 0., peak), spikes


def source_history(cards, days, seed):
    """Return causal voltages at target time, same-day success cues and spikes.

    30% independent daily attendance per source. Truth uses the occurrence
    of any successful prerequisite that day, not the LIF voltage or its decay.
    """
    edges = link_graph(cards, seed)
    rng = np.random.default_rng([seed, 11])
    sources = Students(cards, [seed, 12])
    voltage = np.zeros(cards)
    signals = np.empty((days, cards))
    cues = np.empty((days, cards), dtype=bool)
    spikes = np.empty_like(cues)
    for d in range(days):
        ids = np.flatnonzero(rng.random(cards) < .30)
        grades = np.zeros(cards, dtype=int)
        grades[ids] = sources.review(ids, d+.75, rng.random(len(ids)), rng.random(len(ids)))
        incoming = grades[edges]
        voltage, spikes[d] = input_step(voltage, incoming)
        signals[d] = voltage*np.exp(-.25)
        cues[d] = (incoming > 1).any(axis=1)
    return signals, cues, spikes


def readout(p, voltage, beta):
    """Add beta*V to the direct log odds, preserving endpoints and zero input."""
    return p / (p + (1-p)*np.exp(-beta*voltage))


def should_review(probability, elapsed):
    """Daily grid: review at or below 90% or after the 30-day hard cap."""
    return (probability <= .90) | (elapsed >= 30.)


def _initial(cards, seed):
    model = ScreenedTrace(cards)
    model.observe(np.arange(cards), np.zeros(cards), np.full(cards, 3))
    return model, Students(cards, seed)


def _common_history(seed, signals, assistance, beta):
    """All variants get identical answers every third day. Score the last fifth."""
    days, cards = assistance.shape
    model, students = _initial(cards, seed)
    ids = np.arange(cards)
    rng = np.random.default_rng([seed, 13])
    predictions = {k: [] for k in signals}
    outcomes = []
    start = days//3 - max(1, days//15)
    for i, day in enumerate(range(3, days+1, 3)):
        now = np.full(cards, day, dtype=float)
        if i >= start:
            p = model.predict(ids, now)
            for key, signal in signals.items():
                predictions[key].append(readout(p, signal[day-1], beta))
        grades = students.review(ids, now, rng.random(cards), rng.random(cards),
                                 assistance=assistance[day-1])
        if i >= start:
            outcomes.append(grades > 1)
        model.observe(ids, now, grades)
    result = {}
    for key, forecast in predictions.items():
        loss, rmse = scores(outcomes, forecast)
        result[key] = dict(log_loss=loss, rmse=rmse, test_events=int(np.size(outcomes)),
                           observed=float(np.mean(outcomes)), predicted=float(np.mean(forecast)))
    return result


def _daily(seed, signal, assistance, draws, beta):
    """Reconsider only at daily sessions. Probe before any direct answer.

    Common random numbers are indexed by target and review number across
    schedules. Count only target reviews, as source visits are exogenous.
    """
    days, cards = assistance.shape
    model, students = _initial(cards, seed)
    ids = np.arange(cards)
    counts = np.zeros(cards, dtype=int)
    total = np.zeros(cards)
    for i, cue in enumerate(assistance):
        day = i+1
        p = students.probability(day-students.last, students.half, students.lapse)
        total += p + (1-p)*cue
        forecast = readout(model.predict(ids, day), signal[i], beta)
        due = ids[should_review(forecast, day-model.last)]
        if due.size:
            draw, quality = draws[counts[due], :, due].T
            grades = students.review(due, day, draw, quality, assistance=cue[due])
            model.observe(due, day, grades)
            counts[due] += 1
    return dict(reviews_per_card=float(counts.mean()), retention=float(total.mean()/days),
                min_profile=min(float(total[mask].mean()/days) for _, mask in students.groups()))


def cohort(cards, days, seed, *, transfer, beta=.8, sources=None):
    """Paired trial. Transfer is the fraction of misses rescued by a cue.

    The placebo permutes voltages across targets, preserving daily marginals.
    A gain of zero disables the readout without altering learner responses.
    """
    if days < 3 or not 0 <= transfer <= 1 or not 0 <= beta < np.inf:
        raise ValueError("Invalid duration, transfer probability or membrane gain")
    voltage, cues, _ = source_history(cards, days, seed) if sources is None else sources
    signals = dict(trace=np.zeros_like(voltage), linked=voltage,
                   shuffled=np.roll(voltage, cards//2, axis=1))
    assistance = transfer*cues
    draws = np.random.default_rng([seed, 2]).random((days, 2, cards))
    result = _common_history(seed, signals, assistance, beta)
    for key, signal in signals.items():
        result[key].update(_daily(seed, signal, assistance, draws, beta))
    return result


def _paired(rows, reference, metric):
    """Mean paired change with an approximate 95% normal interval over seeds."""
    diffs = [r["linked"][metric]-r[reference][metric] for r in rows]
    mean = float(np.mean(diffs))
    if len(diffs) == 1:
        return dict(mean=mean, low=None, high=None)
    margin = float(1.96*np.std(diffs, ddof=1)/np.sqrt(len(diffs)))
    return dict(mean=mean, low=mean-margin, high=mean+margin)


def _summary(rows):
    models = {}
    for key, example in rows[0].items():
        models[key] = {name: float(np.mean([r[key][name] for r in rows])) for name in example}
        models[key]["min_profile"] = min(r[key]["min_profile"] for r in rows)
        models[key]["test_events"] = sum(r[key]["test_events"] for r in rows)
    metrics = ("log_loss", "rmse", "reviews_per_card", "retention")
    return dict(models=models, **{
        "linked_minus_"+ref: {m: _paired(rows, ref, m) for m in metrics}
        for ref in ("trace", "shuffled")})


def ablate(seeds, *, cards=1000, days=180):
    """Fixed gain .8, compared under no transfer and 25% rescue of misses."""
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or cards < 6 or days < 3:
        raise ValueError("Need distinct nonnegative seeds, at least six cards and three days")
    trials = {"null": [], "transfer": []}
    spikes = 0
    for seed in seeds:
        sources = source_history(cards, days, seed)
        spikes += int(sources[2].sum())
        for key, strength in (("null", 0.), ("transfer", .25)):
            trials[key].append(cohort(cards, days, seed, transfer=strength, sources=sources))
    return dict(cards=cards, days=days, seeds=seeds, beta=.8, rescue=.25, spikes=spikes,
                **{key: _summary(rows) for key, rows in trials.items()})
