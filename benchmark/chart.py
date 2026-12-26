"""Sample the experimental model between reviews and render its event jumps."""

import numpy as np
from matplotlib.figure import Figure

from .policies import DualTrace


def trajectory(times, ratings, *, policy=DualTrace):
    """Sample day, fast, slow and V. Use model due times when times is None."""
    ratings = np.asarray(ratings)
    if ratings.ndim != 1 or not ratings.size:
        raise ValueError("Supply a nonempty list of grades")
    if times is not None:
        times = np.asarray(times, dtype=float)
        if (times.shape != ratings.shape or not np.isfinite(times).all()
                or np.any(times < 0) or np.any(np.diff(times) < 0)):
            raise ValueError("Supply one grade per finite, nondecreasing, nonnegative day")
    model = policy(1)
    fast = slow = voltage = 0.
    previous = times[0] if times is not None else 0.
    due = previous
    points = [(previous, fast, slow, voltage)]
    for index, grade in enumerate(ratings):
        now = times[index] if times is not None else due
        elapsed = now - previous
        if elapsed:
            for dt in np.linspace(0, elapsed, 65)[1:]:
                points.append((previous+dt, fast*np.exp(-dt/model.params.tau_fast),
                               slow*np.exp(-dt/model.slow_days[0]), voltage*np.exp(-dt/model.params.tau_mem)))
        interval, result = model.review([0], [now], [grade])
        fast, slow, voltage = result.fast[0], result.slow[0], result.voltage[0]
        points.append((now, fast, slow, result.peak[0]))
        if result.fired[0]:
            points.append((now, fast, slow, voltage))
        previous = now
        due = now + interval[0]
    return np.asarray(points).T


def draw(times, ratings, *, policy=DualTrace):
    """Plot evoked membrane potential and fast/slow synaptic weights in days."""
    days, fast, slow, voltage = trajectory(times, ratings, policy=policy)
    fig = Figure(figsize=(9, 5), layout="constrained")
    membrane, weights = fig.subplots(2, 1, sharex=True)
    membrane.plot(days, voltage, color="#335d91", linewidth=2)
    membrane.axhline(1, color="#626262", linestyle=":", label="Fire threshold")
    membrane.set(ylabel="Membrane potential", ylim=(0, max(1.08, voltage.max()*1.08)))
    membrane.legend(loc="upper right")
    weights.plot(days, fast, label="Fast trace", color="#b25419", linewidth=2)
    weights.plot(days, slow, label="Slow trace", color="#176858", linewidth=2, linestyle="--")
    weights.set(xlabel="Time (days)", ylabel="Synaptic weight", ylim=(-0.03, 1.06))
    weights.legend(loc="upper right", ncol=2)
    for ax in (membrane, weights):
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{policy.name} | Memory response to direct reviews", x=0.08, ha="left")
    return fig


def pareto_figure(report):
    """Plot the empirical frontier among calibrated thresholds and the raw reference."""
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.set(title="Screened trace   /   Kalibrasyon ve tekrar yükü",
           xlabel="Kart başına tekrar", ylabel="En düşük grup ortalaması (%)")
    ax.axhline(90, color="#71777c", linestyle=":", label="%90 hedef")
    points = report["pareto"]
    ax.plot([p["reviews_per_card"] for p in points], [100*p["min_profile"] for p in points],
            color="#087466", label="Kalibre edilmiş Pareto eğrisi")
    for p in report["curve"]:
        xy = p["reviews_per_card"], 100*p["min_profile"]
        ax.scatter(*xy, color="#087466")
        ax.annotate(f'%{100*p["target"]:g}', xy, xytext=(4, 6), textcoords="offset points")
    raw = report["before"]
    ax.scatter(raw["reviews_per_card"], 100*raw["min_profile"], marker="D",
               color="#b25419", label="Kalibrasyon öncesi")
    ax.margins(.12, .18)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.15), ncol=3, frameon=False)
    return fig
