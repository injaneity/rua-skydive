import json
import subprocess
import sys
from pathlib import Path

import pytest

from rua_skydive import __main__ as cli
from rua_skydive import trace_check


def test_offline_cli_emits_parseable_results_and_replayable_trace(tmp_path, monkeypatch, capsys):
    path = tmp_path / "demo.jsonl"
    monkeypatch.setenv("OPENAI_API_KEY", "offline-cli-must-not-use-this")
    monkeypatch.setattr(sys, "argv", ["rua-skydive", "--trace", str(path)])
    cli.main()
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(output) == 8 and output[-1]["phase"] == "idle"
    assert output[2]["result"]["holding"] is True
    assert output[-1]["events"] == len(path.read_text().splitlines())
    monkeypatch.setattr(sys, "argv", ["rua-trace", str(path), "--complete"])
    trace_check.main()
    assert json.loads(capsys.readouterr().out) == {
        "status": "conforms",
        "epoch": 7,
        "phase": "idle",
    }


@pytest.mark.parametrize(
    "arguments", [["--cloud", "hold"], ["--live"], ["--mujoco"], ["--live", "hold"]]
)
def test_cli_prevents_implicit_online_demo_or_unauthorized_audio(arguments, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["rua-skydive", *arguments])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_benchmark_checks_a_full_deterministic_cycle():
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_hotpath.py"
    result = subprocess.run(
        [sys.executable, str(script), "--iterations", "5", "--warmup", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["schema"] == 1 and report["hz"] == 100
    assert report["samples_per_cycle"] == [84, 79, 112, 117, 92]
    assert report["total_targets"] == 484 and report["max_final_error_mm"] <= 0.08
    for label in (
        "grounding",
        "ik",
        "trajectory_with_safety",
        "safety_recheck",
        "ast_validation",
        "cell_end_to_end",
    ):
        summary = report["timings_us"][label]
        assert 0 < summary["min"] <= summary["median"] <= summary["p95"] <= summary["max"]
