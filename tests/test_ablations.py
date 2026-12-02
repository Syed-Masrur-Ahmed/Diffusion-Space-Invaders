"""Ablation training configs, the eval plan and submission, and the report (scripts/run_ablations.py)."""

import dataclasses
import importlib.util
import json
import shlex
from pathlib import Path

import pytest
import torch
import yaml

from tests.fixtures import TinyDenoiserNet, make_fake_shard
from tests.test_noise_aug import _flat
from tests.test_rollout import decode, encoded
from wm.config import load_config
from wm.diffusion.edm import EDMConfig
from wm.diffusion.sampler import SamplerConfig
from wm.eval.baselines import CopyLastFrame
from wm.eval.rollout import load_trajectories, rollout
from wm.inference import FRAME_SIZE
from wm.train.trainer import DataSection, ModelSection, RunConfig, TrainSection, load_run_config, run

REPO = Path(__file__).resolve().parents[1]
AUG_YAML = REPO / "configs/train/debug_aug.yaml"
ABLATIONS_YAML = REPO / "configs/eval/ablations.yaml"
TRAIN_CHANGES = {  # each ablation run is debug_aug.yaml with `name` and exactly this change
    "ablate_k1": {"data.K": 1},
    "ablate_k8": {"data.K": 8},
    "ablate_per_frame": {"train.ctx_noise_mode": "per_frame"},
}


def _script():
    spec = importlib.util.spec_from_file_location("run_ablations", REPO / "scripts" / "run_ablations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- configs/train/ablate_*.yaml ----------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(TRAIN_CHANGES))
def test_ablation_configs_differ_from_debug_aug_only_in_name_and_the_ablated_key(name):
    base = _flat(load_run_config(AUG_YAML))
    cfg = _flat(load_run_config(REPO / f"configs/train/{name}.yaml"))
    assert set(cfg) == set(base)
    assert {k for k in base if base[k] != cfg[k]} == {"name", *TRAIN_CHANGES[name]}
    assert cfg["name"] == name and all(cfg[k] == v for k, v in TRAIN_CHANGES[name].items())
    # debug scale, small U-Net, data/debug, the debug_aug steps, seed and context noise
    assert (cfg["model.ch"], cfg["data.dirs"], cfg["train.steps"], cfg["seed"]) == ([64, 128, 256], ["debug"], 50_000, 0)
    assert cfg["train.aug_max"] == 0.7 and cfg["sampler.num_steps"] == 2


def test_script_trains_exactly_the_ablation_configs():
    assert set(_script().TRAIN_RUNS) == set(TRAIN_CHANGES)


@pytest.mark.parametrize("name", sorted(TRAIN_CHANGES))
def test_ablation_configs_train_on_a_fake_shard(tmp_path: Path, name: str):
    """A dry run (5 steps, a val pass, a sample batch) with the config's own K and noise mode."""
    make_fake_shard(tmp_path / "data/fake", 6, [30] * 6, 6, 8, encode_rows=True)
    sets = {"data.root": str(tmp_path / "data"), "data.dirs": "[fake]", "data.batch_size": 4, "data.num_workers": 0,
            "data.val_fraction": 0.5, "model.arch": "tiny", "train.runs_dir": str(tmp_path / "runs"),
            "train.val_windows": 4, "train.n_samples": 2}
    cfg = load_run_config(REPO / f"configs/train/{name}.yaml", [f"{k}={v}" for k, v in sets.items()])
    assert cfg.data.K == TRAIN_CHANGES[name].get("data.K", 4)
    assert run(cfg, dry_run=True) == 0
    assert not (tmp_path / "runs").exists()


# --- Rollout alignment at the ablated context lengths -------------------------------------------


class IndexModel(CopyLastFrame):
    """Predicts the frame after its last context frame (encoded row + 1) and records the actions it gets."""

    def __init__(self, K: int) -> None:
        super().__init__(K, 3, 8, 8)
        self.actions = []

    def predict_next(self, context, actions, num_steps=None, cfg_scale=None, ctx_level=0, generator=None):
        assert context.shape[1] == self.K and actions.shape == (len(context), self.K)
        self.actions.append(actions.clone())
        return torch.stack([encoded(decode(c[-1]) + 1, c[-1]) for c in context])


@pytest.mark.parametrize("K", [1, 8])
def test_rollout_alignment_at_ablated_context_lengths(tmp_path: Path, K: int):
    """Frame j (j >= K) is generated from frames j-K..j-1 with actions a_{j-K}..a_{j-1}."""
    make_fake_shard(tmp_path / "eval", 2, [40, 30], 8, 8, encode_rows=True)
    T = 10
    traj = load_trajectories([tmp_path / "eval"], n=2, length=K + T, start=3)
    frames = torch.from_numpy(traj.frames).movedim(-1, -3).float() / 127.5 - 1
    actions = torch.from_numpy(traj.actions)
    model = IndexModel(K)
    gen = rollout(model, frames[:, :K], actions[:, :K + T - 1], T)
    for b in range(2):
        assert [decode(g) for g in gen[b]] == [decode(f) for f in frames[b, K:]]
    for step, a in enumerate(model.actions):
        j = K + step
        assert torch.equal(a, actions[:, j - K:j])


# --- configs/eval/ablations.yaml and the plan --------------------------------------------------


def test_ablations_config_follows_d11():
    cfg = load_config(ABLATIONS_YAML)
    assert cfg["steps"] == [1, 2, 3, 5, 10] and cfg["weights"] == [1, 1.5, 2, 3]
    assert (cfg["rollouts"]["T"], cfg["rollouts"]["n"]) == (100, 64)
    assert cfg["sensitivity"]["n"] == 64 and cfg["counterfactual"]["n"] == 64
    assert (cfg["num_steps"], cfg["cfg_scale"]) == (2, 1)  # D11
    assert cfg["final_ckpt"] == "runs/20261118-0501_final/checkpoints/ckpt_last.pt"
    assert cfg["evals"] == ["rollouts", "sensitivity", "counterfactual"]
    assert cfg["slurm"]["partition"] == "gpuq" and cfg["slurm"]["gres"] == "gpu:nvidia_l40s:1"


def test_ablation_variants():
    m = _script()
    plan = m.ablations(load_config(ABLATIONS_YAML))
    assert list(plan) == ["context_length", "context_noise", "steps", "cfg"]
    models = {name: [v.model for v in a.variants] for name, a in plan.items()}
    assert models["context_length"] == ["copy_last", "ablate_k1", "cp4_aug_ckpt", "ablate_k8"]
    assert models["context_noise"] == ["copy_last", "cp4_noaug_ckpt", "cp4_aug_ckpt", "ablate_per_frame"]
    assert [v.num_steps for v in plan["steps"].variants[1:]] == [1, 2, 3, 5, 10]
    assert [v.cfg_scale for v in plan["cfg"].variants[1:]] == [1, 1.5, 2, 3]
    assert set(models["steps"][1:]) == set(models["cfg"][1:]) == {"final_ckpt"}
    assert (plan["context_length"].data, plan["context_noise"].data, plan["steps"].data, plan["cfg"].data) == (
        "debug", "debug", "full", "full")
    for a in plan.values():
        assert len({v.slug for v in a.variants}) == len(a.variants)


def _sets(argv: list[str]) -> dict:
    """--set key=value pairs of an argv, values parsed as YAML."""
    return {k: yaml.safe_load(v) for k, _, v in (argv[i + 1].partition("=") for i, a in enumerate(argv) if a == "--set")}


def test_eval_calls_pass_sampler_settings_and_data_dirs(tmp_path: Path):
    m = _script()
    cfg = load_config(ABLATIONS_YAML, [f"data_root={tmp_path}/data", f"out_dir={tmp_path}/out"])
    plan = m.ablations(cfg)
    for name, ablation in plan.items():
        models = {v.slug: "copy_last" if v.model == "copy_last" else f"ckpt_{v.slug}.pt" for v in ablation.variants}
        calls = m.eval_calls(cfg, name, ablation, models)
        kinds = {(c.variant, c.kind) for c in calls}
        for v in ablation.variants:
            expected = {"rollouts"} if v.model == "copy_last" else {"rollouts", "sensitivity", "counterfactual"}
            assert {k for s, k in kinds if s == v.slug} == expected
        for c in calls:
            sets = _sets(c.argv)
            v = next(v for v in ablation.variants if v.slug == c.variant)
            assert str(c.out).startswith(f"{tmp_path}/out/{name}/{c.kind}/{v.slug}")
            if c.kind == "sensitivity":
                assert sets["model"] == models[v.slug] and sets["include_copy_last"] is False
                assert sets["data.dataset_dirs"] == [f"{tmp_path}/data/{ablation.data}"]
                assert sets["weights"] == [v.cfg_scale or 1] and sets["num_steps"] == (v.num_steps or 2)
                continue
            assert models[v.slug] in c.argv[c.argv.index("--models") + 1:]
            assert sets["dataset_dirs"] == [f"{tmp_path}/data/eval"]
            # always explicit: the debug_* checkpoints store num_steps 3, D11 is 2
            assert sets["num_steps"] == (v.num_steps or 2) and sets["cfg_scale"] == (v.cfg_scale or 1)
            if c.kind == "rollouts":
                assert (sets["T"], sets["n"]) == (100, 64)
            else:
                assert sets["idm"] == cfg["idm"] and sets["n"] == 64 and sets["calibrate"] is False


def _tiny_ckpt(path: Path, K: int = 4) -> Path:
    torch.manual_seed(K)
    net = TinyDenoiserNet(C=3, K=K, hidden=8)
    torch.nn.init.normal_(net.out.weight, std=0.1)
    cfg = RunConfig(name="test", seed=0, data=DataSection(K=K), model=ModelSection(arch="tiny", tiny_hidden=8),
                    edm=EDMConfig(), sampler=SamplerConfig(num_steps=3), train=TrainSection())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "ema": net.state_dict(), "optimizer": {}, "scheduler": {}, "step": 1,
                "config": dataclasses.asdict(cfg), "rng_states": {}}, path)
    return path


def test_finished_ckpt_is_the_newest_run_with_the_step_file(tmp_path: Path):
    m = _script()
    runs = tmp_path / "runs"
    _tiny_ckpt(runs / "20261201-0100_ablate_k1/checkpoints/ckpt_0050000.pt", K=1)
    _tiny_ckpt(runs / "20261202-0100_ablate_k1/checkpoints/ckpt_0050000.pt", K=1)
    _tiny_ckpt(runs / "20261203-0100_ablate_k1/checkpoints/ckpt_last.pt", K=1)  # newest, not finished
    _tiny_ckpt(runs / "20261204-0100_ablate_k10/checkpoints/ckpt_0050000.pt", K=1)  # another name
    assert m.finished_ckpt(runs, "ablate_k1", "ckpt_0050000.pt") == runs / "20261202-0100_ablate_k1/checkpoints/ckpt_0050000.pt"
    assert m.finished_ckpt(runs, "ablate_k8", "ckpt_0050000.pt") is None
    assert m.finished_ckpt(tmp_path / "missing", "ablate_k1", "ckpt_0050000.pt") is None


def test_resolve_models_names_unfinished_runs(tmp_path: Path):
    m = _script()
    cfg = load_config(ABLATIONS_YAML, [f"runs_dir={tmp_path}/runs"])
    plan = m.ablations(cfg)
    with pytest.raises(FileNotFoundError, match="ablate_k1.*ablate_k8"):
        m.resolve_models(cfg, plan["context_length"])
    models = m.resolve_models(cfg, plan["steps"])
    assert models["copy_last"] == "copy_last" and models["n10"] == cfg["final_ckpt"]


# --- Submission (Slurm) --------------------------------------------------------------------------


class FakeSbatch:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, argv: list[str], env: dict[str, str]) -> str:
        self.calls.append((argv, env))
        return str(1000 + len(self.calls))


def test_submit_trains_then_evaluates_with_dependencies(tmp_path: Path):
    m = _script()
    overrides = [f"runs_dir={tmp_path}/runs", "data_root=/scratch/wm/data"]
    cfg = load_config(ABLATIONS_YAML, overrides)
    _tiny_ckpt(tmp_path / "runs/20261201-0100_ablate_k1/checkpoints/ckpt_0050000.pt", K=1)  # already finished
    sbatch = FakeSbatch()
    m.submit(cfg, ABLATIONS_YAML, overrides, list(m.ablations(cfg)), sbatch)

    train = [(a, e) for a, e in sbatch.calls if "CONFIG" in e]
    assert [e["CONFIG"] for _, e in train] == ["configs/train/ablate_k8.yaml", "configs/train/ablate_per_frame.yaml"]
    for argv, _ in train:
        assert argv[-3:] == ["scripts/slurm/train.sbatch", "--set", "data.root=/scratch/wm/data"]
        assert "--partition=gpuq" in argv and "--gres=gpu:nvidia_l40s:1" in argv and "--time=06:00:00" in argv
    evals = {e["CMD"].split("--only ")[1]: a for a, e in sbatch.calls if "CMD" in e}
    assert list(evals) == ["context_length", "context_noise", "steps", "cfg"]
    assert "--dependency=afterok:1001" in evals["context_length"]  # waits for ablate_k8 only
    assert "--dependency=afterok:1002" in evals["context_noise"]
    assert not any(a.startswith("--dependency") for a in evals["steps"] + evals["cfg"])
    cmd = next(e["CMD"] for a, e in sbatch.calls if "CMD" in e)
    assert cmd.startswith(f"python scripts/run_ablations.py eval --config {shlex.quote(str(ABLATIONS_YAML))}")  # quoted if the path has spaces
    assert "--set data_root=/scratch/wm/data" in cmd  # the eval job sees the same overrides
    assert all(a[-1] == "scripts/slurm/eval.sbatch" and "--time=03:00:00" in a for a in evals.values())


def test_submit_only_trains_what_the_chosen_ablations_need(tmp_path: Path):
    m = _script()
    cfg = load_config(ABLATIONS_YAML, [f"runs_dir={tmp_path}/runs"])
    sbatch = FakeSbatch()
    m.submit(cfg, ABLATIONS_YAML, [], ["steps", "cfg"], sbatch)
    assert all("CMD" in e for _, e in sbatch.calls) and len(sbatch.calls) == 2


def test_dry_run_prints_and_submits_nothing(tmp_path: Path, capsys, monkeypatch):
    m = _script()
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: pytest.fail("dry run ran a command"))
    m.main(["submit", "--config", str(ABLATIONS_YAML), "--set", f"runs_dir={tmp_path}/runs", "--dry-run"])
    out = capsys.readouterr().out
    assert "CONFIG=configs/train/ablate_k1.yaml sbatch" in out
    assert "--dependency=afterok:<ablate_k1>:<ablate_k8>" in out and out.count("scripts/slurm/eval.sbatch") == 4


# --- Evals and report on fake data ------------------------------------------------------------


def _fake_setup(tmp_path: Path, evals: list[str], data: Path | None = None) -> Path:
    """An ablations.yaml pointing at fake shards and tiny checkpoints; returns its path."""
    root = tmp_path / "data"
    for name in ("debug", "full", "eval"):
        if data is not None:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).symlink_to(data)
        else:
            make_fake_shard(root / name, 3, [24, 22, 26], FRAME_SIZE, FRAME_SIZE, encode_rows=False)
    runs = tmp_path / "runs"
    for name, K in (("ablate_k1", 1), ("ablate_k8", 8), ("ablate_per_frame", 4)):
        _tiny_ckpt(runs / f"20261201-0100_{name}/checkpoints/ckpt_0050000.pt", K=K)
    cfg = load_config(ABLATIONS_YAML)
    cfg.update(data_root=str(root), runs_dir=str(runs), out_dir=str(tmp_path / "out"),
               figures_dir=str(tmp_path / "figures"), steps=[1, 2], weights=[1, 2], evals=evals, idm=None,
               final_ckpt=str(_tiny_ckpt(runs / "x_final/checkpoints/ckpt_last.pt")),
               cp4_aug_ckpt=str(_tiny_ckpt(runs / "x_debug_aug/checkpoints/ckpt_last.pt")),
               cp4_noaug_ckpt=str(_tiny_ckpt(runs / "x_debug_noaug/checkpoints/ckpt_last.pt")))
    cfg["rollouts"].update(T=4, n=2, start=0, metrics=["psnr"], batch_size=4)
    cfg["sensitivity"].update(n=2, grid_n=1, **{"data.val_fraction": 1.0})
    cfg["counterfactual"].update(n=2, horizon=4, min_step=40, batch_size=6)
    path = tmp_path / "ablations.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_eval_and_report_end_to_end(tmp_path: Path):
    m = _script()
    path = _fake_setup(tmp_path, ["rollouts", "sensitivity"])
    m.main(["eval", "--config", str(path)])
    out = tmp_path / "out"
    assert (out / "context_length/rollouts/k8/metrics.json").is_file()
    assert (out / "context_length/rollouts/copy_last/metrics.json").is_file()
    assert len(list((out / "cfg/sensitivity/w2").glob("*/sensitivity.json"))) == 1
    assert not (out / "steps/counterfactual").exists()

    stamp = (out / "context_length/rollouts/k8/metrics.json").stat().st_mtime_ns
    m.main(["eval", "--config", str(path), "--only", "context_length"])  # finished evals are skipped
    assert (out / "context_length/rollouts/k8/metrics.json").stat().st_mtime_ns == stamp

    k8 = json.loads((out / "context_length/rollouts/k8/metrics.json").read_text())
    (entry,) = k8["models"].values()
    assert entry["K"] == 8 and k8["num_steps"] == 2 and k8["cfg_scale"] == 1
    n1 = json.loads((out / "steps/rollouts/n1/metrics.json").read_text())
    assert n1["num_steps"] == 1

    # a counterfactual result for one variant, as eval_counterfactual.py writes it
    cf_dir = out / "cfg/counterfactual/w2"
    cf_dir.mkdir(parents=True)
    real = {"ordering_accuracy": 0.5, "dx_per_step": {"LEFT": -0.6, "NOOP": -0.25, "RIGHT": 0.27},
            "fire_response": {"p": 0.625, "n": 192}, "idm": {"move": 0.689, "fire": 0.575}}
    model = {**real, "ordering_accuracy_real_ordered": 34 / 36, "n_real_ordered": 36, "seconds": 112.0,
             "fire_response": {"p": 0.552, "n": 192}}
    (cf_dir / "metrics.json").write_text(json.dumps({"branches": [], "results": {"real": real, "x@ctx0": model}}))

    md = m.report(load_config(path))
    text = md.read_text()
    figures = tmp_path / "figures"
    assert md == figures / "ablation_results.md"
    for name in ("context_length", "context_noise", "steps", "cfg"):
        assert f"## {name}" in text and (figures / f"ablation_{name}.png").stat().st_size > 0
    for label in ("K=1", "K=8", "per_frame", "N=1", "N=2", "w=2", "copy-last", "real emulator"):
        assert f"| {label} " in text
    psnr = entry["metrics"]["psnr"]
    assert f"{psnr['mean'][0]:.2f} ± {psnr['ci95'][0]:.2f}" in text
    w2 = next(line for line in text.splitlines() if line.startswith("| w=2 ") and "34/36" in line)
    assert "0.552" in w2 and "−0.600" in w2 and "112" in w2
    assert "not run" in text  # counterfactuals of every other variant


@pytest.mark.env
def test_eval_with_counterfactuals_on_real_emulator_data(tmp_path: Path):
    """Every eval, counterfactuals included, on a tiny real shard (seeded episodes the emulator replays)."""
    from tests.test_control import collect_real

    m = _script()
    path = _fake_setup(tmp_path, ["rollouts", "counterfactual"], data=collect_real(tmp_path / "real"))
    m.main(["eval", "--config", str(path), "--only", "context_length"])
    out = tmp_path / "out/context_length/counterfactual"
    results = {v: json.loads((out / v / "metrics.json").read_text()) for v in ("k1", "k4", "k8")}
    assert results["k1"]["branches"] == results["k8"]["branches"]  # same branches for every K
    for r in results.values():
        assert set(r["results"]) == {"real", next(k for k in r["results"] if k != "real")}
    text = m.report(load_config(path)).read_text()
    assert "| real emulator " in text
