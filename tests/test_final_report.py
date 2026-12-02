"""Results report: source loading, table filling, figures, and docs/results.md matching the committed results."""

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _report():
    spec = importlib.util.spec_from_file_location("final_report", REPO / "scripts/final_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _curve(v: float, T: int = 3) -> dict:
    return {"h": list(range(1, T + 1)), "mean": [v + t for t in range(T)], "ci95": [0.1] * T}


def _rollouts(path: Path, tag: str, v: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"trajectories": [], "models": {
        tag: {"metrics": {m: _curve(v) for m in ("psnr", "ssim", "lpips")}}}}))
    return path


def test_run_name_strips_stamp_step_and_ctx():
    r = _report()
    assert r.run_name("20261118-0501_final_ckpt_last@ctx0") == "final"
    assert r.run_name("20261120-1753_m2_r0_ckpt_0050000") == "m2_r0"
    assert r.run_name("20261120-2017_m2_r0_seed1_ckpt_0050000@ctx0") == "m2_r0_seed1"
    assert r.run_name("copy_last") == "copy_last" and r.run_name("real") == "real"


def test_load_picks_one_model_by_run_name_and_unwraps_single_model_rollouts(tmp_path):
    r = _report()
    multi = tmp_path / "cf.json"
    multi.write_text(json.dumps({"results": {"real": {"x": 0}, "20261120-1753_m2_r0_ckpt_0050000@ctx0": {"x": 1},
                                             "20261120-2017_m2_r0_seed1_ckpt_0050000@ctx0": {"x": 2}}}))
    assert r.load(f"{multi}::m2_r0") == {"x": 1}  # not m2_r0_seed1
    assert r.load(f"{multi}::real") == {"x": 0}
    with pytest.raises(KeyError):
        r.load(f"{multi}::final")
    roll = _rollouts(tmp_path / "roll/metrics.json", "copy_last", 30.0)
    assert r.load(str(roll))["metrics"]["psnr"]["mean"][0] == 30.0
    assert r.load(str(tmp_path / "nope.json")) is None


def test_rollout_table_reads_each_horizon_and_marks_missing_sources(tmp_path):
    r = _report()
    roll = _rollouts(tmp_path / "a/metrics.json", "copy_last", 30.0)
    table = r.rollout_table({"A": str(roll), "B": str(tmp_path / "b/metrics.json")}, "psnr", [1, 3, 5])
    lines = table.splitlines()
    assert lines[0] == "| Model | h=1 | h=3 | h=5 |"
    assert lines[2] == "| A | 30.00 ± 0.10 | 32.00 ± 0.10 | - |"  # h=5 is beyond T=3
    assert lines[3].startswith("| B | not run yet (`") and lines[3].count("|") == 5


def test_fill_replaces_only_marked_tables_and_requires_every_marker():
    r = _report()
    text = "intro\n<!-- table: a -->\nold\n<!-- /table -->\nmiddle\n<!-- table: b -->\n<!-- /table -->\nend\n"
    out = r.fill(text, {"a": "| new |", "b": "| b |"})
    assert out == "intro\n<!-- table: a -->\n| new |\n<!-- /table -->\nmiddle\n<!-- table: b -->\n| b |\n<!-- /table -->\nend\n"
    assert r.fill(out, {"a": "| new |", "b": "| b |"}) == out
    with pytest.raises(KeyError):
        r.fill(text, {"a": "x", "c": "y"})


def test_figures_plot_available_models_and_skip_empty_tables(tmp_path):
    r = _report()
    roll = _rollouts(tmp_path / "a/metrics.json", "copy_last", 30.0)
    cfg = {"fig_dir": str(tmp_path / "figs"), "figures": {"one.png": "t1", "none.png": "t2"},
           "t1": {"A": str(roll), "B": str(tmp_path / "missing.json")}, "t2": {"C": str(tmp_path / "missing.json")}}
    assert r.figures(cfg) == [tmp_path / "figs/one.png"]
    assert (tmp_path / "figs/one.png").stat().st_size > 0


def test_committed_results_md_matches_the_committed_result_files(monkeypatch):
    monkeypatch.chdir(REPO)
    assert _report().main(["check", "--config", "configs/eval/final.yaml"]) == 0
