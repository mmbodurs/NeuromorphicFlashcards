import json

from benchmark.__main__ import main
from benchmark.arena import evaluate, _workload
from benchmark.policies import DualTrace, ConsolidatedTrace
from snn.dual_trace import DEFAULT


def test_longer_consolidation_reduces_load_across_profiles():
    model = ConsolidatedTrace(1)
    assert model.params.target == DEFAULT.target == 0.9
    assert (model.params.min_days, model.params.max_days) == (DEFAULT.min_days, DEFAULT.max_days)
    trial = _workload(ConsolidatedTrace, 1000, 180, 62)
    baseline = _workload(DualTrace, 1000, 180, 62)
    assert trial["reviews"] < baseline["reviews"] / 4
    assert trial["intervals"]["review_recall"] >= 0.9
    assert all(group["retention"] >= 0.9 for group in trial["profiles"])


def test_expanding_comparison_preserves_reference_rows():
    settings = dict(cards=11, events=10, days=6, seed=71)
    original = evaluate(**settings)
    expanded = evaluate(**settings, compare_traces=True)
    assert expanded[:len(original)] == original
    tuned = next(r for r in expanded if r["model"] == ConsolidatedTrace.name)
    assert tuned["test_events"] == 22 and tuned["log_loss"] > 0
    assert tuned["parameters"]["target"] == 0.9
    assert tuned["parameters"]["tau_slow"] == 225


def test_compare_traces_entrypoint(capsys):
    main(["run", "--compare-traces", "--days", "4", "--events", "5", "--cards", "10", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["settings"]["compare_traces"] is True
    assert {DualTrace.name, ConsolidatedTrace.name} <= {r["model"] for r in report["results"]}


def test_screened_schedule_matches_selected_parameters_and_delayed_target():
    from benchmark.policies import ScreenedTrace
    from benchmark.trace_search import Candidate

    selected = Candidate(20, 0.09, 0.5, 300, 0.55, 0.15, 0.4)
    assert ScreenedTrace(1).parameters() == selected.build(1).parameters()
    result = _workload(ScreenedTrace, 1000, 180, 2500, sessions_per_day=1, gain_scale=0.75)
    assert result["reviews_per_card"] < 70
    assert min(profile["retention"] for profile in result["profiles"]) >= 0.90


def test_screened_model_in_cli_and_plot(capsys, tmp_path):
    main(["run", "--compare-traces", "--cards", "10", "--days", "3", "--events", "5", "--json"])
    report = json.loads(capsys.readouterr().out)
    screened, = [r for r in report["results"] if r["model"] == "Screened trace"]
    assert screened["parameters"]["target"] == 0.9
    path = tmp_path / "screened.png"
    main(["plot", "--model", "screened", "--scheduled", "--output", str(path)])
    assert path.read_bytes().startswith(b"\x89PNG")
