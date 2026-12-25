"""Sample the experimental model between reviews and render its event jumps."""

import numpy as np
from matplotlib.figure import Figure

from snn.dual_trace import DEFAULT, advance


def trajectory(times, ratings):
    """Return day, fast, slow, V samples; duplicate times show impulses and resets."""
    times = np.asarray(times, dtype=float)
    ratings = np.asarray(ratings)
    if (times.ndim != 1 or not times.size or times.shape != ratings.shape
            or not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) < 0)):
        raise ValueError("Supply one grade per finite, nondecreasing, nonnegative day")
    fast = slow = voltage = 0.
    previous = times[0]
    points = [(previous, fast, slow, voltage)]
    for now, grade in zip(times, ratings):
        elapsed = now - previous
        if elapsed:
            for dt in np.linspace(0, elapsed, 65)[1:]:
                points.append((previous+dt, fast*np.exp(-dt/DEFAULT.tau_fast),
                               slow*np.exp(-dt/DEFAULT.tau_slow), voltage*np.exp(-dt/DEFAULT.tau_mem)))
        result = advance(fast, slow, voltage, elapsed, grade)
        fast, slow, voltage = result.fast, result.slow, result.voltage
        points.append((now, fast, slow, result.peak))
        if result.fired:
            points.append((now, fast, slow, voltage))
        previous = now
    return np.asarray(points).T


def draw(times, ratings):
    """Plot evoked membrane potential and fast/slow synaptic weights in days."""
    days, fast, slow, voltage = trajectory(times, ratings)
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
    fig.suptitle("Memory response to direct reviews", x=0.08, ha="left")
    return fig
