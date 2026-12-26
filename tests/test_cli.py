import json
import subprocess
import sys

import numpy as np
import pytest

from benchmark.chart import trajectory, draw
from benchmark.__main__ import main
from benchmark.policies import AdaptiveTrace, ConsolidatedTrace


def test_trajectory_separates_leak_injection_and_spike_reset():
    days, fast, slow, voltage = trajectory([0]*6 + [1], [3]*7)
    assert np.all(np.diff(days) >= 0)
    assert (fast[0], slow[0], voltage[0]) == (0, 0, 0)
    peaks = np.flatnonzero(voltage >= 1)
    assert len(peaks) > 0
    for i in peaks:
        assert voltage[i+1] == 0 and days[i+1] == days[i]
    before = np.flatnonzero(days == 1)[0]
    previous = np.flatnonzero(days == 0)[-1]
    assert fast[before] == pytest.approx(fast[previous] / np.e)
    assert slow[before] == pytest.approx(slow[previous] * np.exp(-1/30))
    fig = draw([0, 1], [2, 3])
    assert len(fig.axes) == 2 and len(fig.axes[1].lines) == 2


@pytest.mark.parametrize("days,grades", [([], []), ([0, 1], [3]), ([1, 0], [2, 3]),
                                        ([0, np.nan], [3, 3]), ([0], [0])])
def test_invalid_trajectory(days, grades):
    with pytest.raises(ValueError):
        trajectory(days, grades)


def test_module_entrypoint_writes_png_outside_project(tmp_path):
    out = tmp_path / "sample.png"
    result = subprocess.run([sys.executable, "-B", "-m", "benchmark", "plot",
                             "--output", str(out), "--times", "0,0.5,2",
                             "--ratings", "3,1,4"], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_benchmark_json(capsys):
    main(["run", "--cards", "5", "--events", "5", "--days", "2", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["settings"] == {"cards": 5, "events": 5, "days": 2, "seed": 421}
    assert len(report["results"]) == 4


@pytest.mark.parametrize("lowest,groups_met", [(0.89999, "no"), (0.90, "yes")])
def test_cli_separates_average_profile_and_card_targets(monkeypatch, capsys, lowest, groups_met):
    row = dict(model="SM-2", log_loss=None, rmse=None, reviews_per_card=5,
               retention=(0.96 + lowest)/2, met_target=True, cards_below_target=1,
               profiles=[{"retention": 0.96}, {"retention": lowest}],
               calibration=dict(model="Fitted SM-2", log_loss=0.4, rmse=0.3, training_events=44))
    monkeypatch.setattr("benchmark.arena.evaluate", lambda **kwargs: [row])
    main(["run", "--cards", "4"])
    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if line.startswith("Model"))
    assert "Mean>=90%" in header and "Min group" in header
    assert "Groups>=90%" in header and "Cards<90%" in header
    result = next(line for line in lines if line.startswith("SM-2 ")).split()
    assert result[-4:] == ["yes", f"{lowest:.2%}", groups_met, "1"]


def test_extensionless_plot_reports_actual_output(tmp_path, capsys):
    main(["plot", "--output", str(tmp_path / "result")])
    assert capsys.readouterr().out.strip() == str(tmp_path / "result.png")
    assert (tmp_path / "result.png").is_file()


@pytest.mark.parametrize("policy", [ConsolidatedTrace, AdaptiveTrace])
def test_weight_curves_follow_the_selected_schedule(policy):
    grades = [3, 3, 2, 4, 4, 1, 3, 3]
    days, fast, slow, _ = trajectory(None, grades, policy=policy)
    reference = policy(1)
    now = np.zeros(1)
    for grade in grades:
        interval = reference.update([0], now, [grade])
        index = np.flatnonzero(np.isclose(days, now[0], rtol=0, atol=1e-9))[-1]
        assert fast[index] == pytest.approx(reference.fast[0])
        assert slow[index] == pytest.approx(reference.slow[0])
        now += interval
    assert days[-1] == pytest.approx(now[0]-interval[0])


def test_cli_scheduled_adaptive_plot_and_mutually_exclusive_times(tmp_path):
    args = ["plot", "--model", "adaptive", "--scheduled", "--ratings", "3,4,2,1",
            "--output", str(tmp_path / "adaptive.png")]
    main(args)
    assert (tmp_path / "adaptive.png").is_file()
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--times", "0,1,2,3"])
