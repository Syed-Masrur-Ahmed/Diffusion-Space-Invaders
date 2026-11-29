"""CP6-C ablations: train the debug-scale runs, evaluate every variant, write the tables and plots.

    python scripts/run_ablations.py submit --config configs/eval/ablations.yaml --set data_root=<scratch>/data [--dry-run]
    python scripts/run_ablations.py eval --config configs/eval/ablations.yaml [--only steps cfg]
    python scripts/run_ablations.py report --config configs/eval/ablations.yaml

Ablations (ROADMAP CP6-C), each next to copy-last:
- context_length: K = 1, 4, 8 (small U-Net, data/debug, 50k steps, seed 0; K=4 is the CP4-B aug-on run)
- context_noise: off and shared (the two CP4-B runs), per_frame
- steps: Euler N in `steps` on the final model (inference only)
- cfg: action CFG weight w in `weights` on the final model (inference only)

`submit` sends one train.sbatch job per unfinished ablate_* run, then one eval.sbatch job per
ablation that waits for the runs it needs. That job runs `eval --only <ablation>`: per variant,
rollouts (metrics vs horizon), action sensitivity (LEFT vs RIGHT) and counterfactuals (CP5-A
controllability), skipping evals whose output already exists. `report` writes
<figures_dir>/ablation_results.md and ablation_<ablation>.png from the outputs that exist.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the eval scripts that `eval` runs in-process

from wm.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TRAIN_RUNS = ("ablate_k1", "ablate_k8", "ablate_per_frame")  # configs/train/<name>.yaml
ABLATIONS = ("context_length", "context_noise", "steps", "cfg")
EVAL_CONFIGS = {"rollouts": "configs/eval/rollouts.yaml", "sensitivity": "configs/eval/action_sensitivity.yaml",
                "counterfactual": "configs/eval/counterfactual.yaml"}
Sbatch = Callable[[list[str], dict[str, str]], str]  # (sbatch arguments, extra environment) -> job id


@dataclass(frozen=True)
class Variant:
    """One row of an ablation: a model and the sampler settings it is evaluated with."""

    slug: str                       # output directory name
    label: str                      # table row and plot legend
    model: str                      # "copy_last", a config key holding a checkpoint path, or an ablate_* run name
    num_steps: int | None = None    # None: the config's D11 num_steps
    cfg_scale: float | None = None  # None: the config's D11 cfg_scale


@dataclass(frozen=True)
class Ablation:
    """Variants compared in one table and one plot."""

    data: str                # dataset dir under data_root whose val windows score action sensitivity
    variants: list[Variant]
    note: str


@dataclass(frozen=True)
class EvalCall:
    """One eval script run: `argv` for its main(), writing into `out`."""

    variant: str
    kind: str
    out: Path
    argv: list[str]


COPY_LAST = Variant("copy_last", "copy-last", "copy_last")


def ablations(cfg: dict) -> dict[str, Ablation]:
    """The four CP6-C ablations, in report order."""
    plan = {
        "context_length": Ablation("debug", [
            COPY_LAST, Variant("k1", "K=1", "ablate_k1"), Variant("k4", "K=4", "cp4_aug_ckpt"),
            Variant("k8", "K=8", "ablate_k8")],
            "Small U-Net, data/debug, 50k steps, seed 0, context noise 0.7 shared; K=4 is the CP4-B aug-on run. "
            "h counts generated frames, so in each trajectory a K=8 rollout starts 7 rows later than K=1."),
        "context_noise": Ablation("debug", [
            COPY_LAST, Variant("off", "off", "cp4_noaug_ckpt"), Variant("shared", "shared", "cp4_aug_ckpt"),
            Variant("per_frame", "per_frame", "ablate_per_frame")],
            "Small U-Net, data/debug, 50k steps, seed 0, K=4; off (aug_max 0) and shared (aug_max 0.7) are the "
            "CP4-B runs, per_frame draws an independent level per context frame. Inference uses ctx_level 0."),
        "steps": Ablation("full", [COPY_LAST, *(Variant(f"n{n}", f"N={n}", "final_ckpt", num_steps=int(n))
                                                for n in cfg["steps"])],
                          "Final model (base U-Net, data/full), Euler, w = 1; inference only."),
        "cfg": Ablation("full", [COPY_LAST, *(Variant(f"w{w:g}", f"w={w:g}", "final_ckpt", cfg_scale=float(w))
                                              for w in cfg["weights"])],
                        "Final model, Euler N=2; inference only. Any w other than 1 doubles the denoiser batch."),
    }
    assert tuple(plan) == ABLATIONS
    return plan


def _stamp_key(run_dir: Path) -> tuple:
    date, hm, *n = run_dir.name.partition("_")[0].split("-")  # <YYYYmmdd>-<HHMM>[-n], as new_run_dir names them
    return date, hm, int(n[0]) if n else 0


def finished_ckpt(runs_dir: Path, name: str, step_file: str) -> Path | None:
    """checkpoints/<step_file> of the newest runs_dir/<stamp>_<name> run that wrote it, or None."""
    if not Path(runs_dir).is_dir():
        return None
    done = [d for d in Path(runs_dir).iterdir()
            if d.name.partition("_")[2] == name and (d / "checkpoints" / step_file).is_file()]
    return max(done, key=_stamp_key) / "checkpoints" / step_file if done else None


def resolve_models(cfg: dict, ablation: Ablation) -> dict[str, str]:
    """copy_last or a checkpoint path per variant slug; raises if an ablate_* run has not finished."""
    models, missing = {}, []
    for v in ablation.variants:
        if v.model == "copy_last":
            models[v.slug] = "copy_last"
        elif v.model in TRAIN_RUNS:
            ckpt = finished_ckpt(Path(cfg["runs_dir"]), v.model, cfg["train_step_file"])
            missing += [v.model] if ckpt is None else []
            models[v.slug] = str(ckpt)
        else:
            models[v.slug] = str(cfg[v.model])
    if missing:
        raise FileNotFoundError(f"no {cfg['train_step_file']} in {cfg['runs_dir']} for: {', '.join(missing)}")
    return models


def _sets(overrides: dict) -> list[str]:
    """--set arguments. JSON values are YAML, so load_config parses them back to the same types."""
    return [a for k, v in overrides.items() for a in ("--set", f"{k}={json.dumps(v)}")]


def eval_calls(cfg: dict, name: str, ablation: Ablation, models: dict[str, str]) -> list[EvalCall]:
    """Every eval of every variant (copy-last: rollouts only), with explicit D11 sampler settings."""
    root, out = Path(cfg["data_root"]), Path(cfg["out_dir"]) / name
    calls = []
    for v in ablation.variants:
        spec = models[v.slug]
        steps = cfg["num_steps"] if v.num_steps is None else v.num_steps
        w = cfg["cfg_scale"] if v.cfg_scale is None else v.cfg_scale
        for kind in cfg["evals"]:
            if spec == "copy_last" and kind != "rollouts":
                continue
            d = out / kind / v.slug
            if kind == "sensitivity":
                argv = _sets({"model": spec, "weights": [w], "num_steps": steps, "include_copy_last": False,
                              "data.dataset_dirs": [str(root / ablation.data)], "out_dir": str(d), **cfg[kind]})
            else:
                extra = {"idm": cfg["idm"]} if kind == "counterfactual" else {}
                argv = ["--models", spec, *_sets({"dataset_dirs": [str(root / "eval")], "num_steps": steps,
                                                  "cfg_scale": w, **extra, "out_dir": str(d), **cfg[kind]})]
            calls.append(EvalCall(v.slug, kind, d, ["--config", str(REPO / EVAL_CONFIGS[kind]), *argv]))
    return calls


def _done(call: EvalCall) -> bool:
    if call.kind == "sensitivity":
        return any(call.out.glob("*/sensitivity.json"))
    return (call.out / "metrics.json").is_file()


def run_evals(cfg: dict, names: list[str]) -> None:
    """Run the missing evals of the named ablations in this process."""
    import action_sensitivity
    import eval_counterfactual
    import eval_rollouts

    mains = {"rollouts": eval_rollouts.main, "sensitivity": action_sensitivity.main,
             "counterfactual": eval_counterfactual.main}
    plan = ablations(cfg)
    for name in names:
        for call in eval_calls(cfg, name, plan[name], resolve_models(cfg, plan[name])):
            tag = f"{name}/{call.kind}/{call.variant}"
            if _done(call):
                print(f"skip {tag}: {call.out} exists")
                continue
            print(f"== {tag}", flush=True)
            mains[call.kind](call.argv)


# --- Submission (Discovery) ------------------------------------------------------------------


def submit(cfg: dict, config_path: Path, overrides: list[str], names: list[str], sbatch: Sbatch) -> None:
    """Train each unfinished ablate_* run the named ablations use, then one eval job per ablation after them."""
    s = cfg["slurm"]
    common = [f"--partition={s['partition']}", f"--gres={s['gres']}"]
    plan = ablations(cfg)
    jobs = {}
    for run in TRAIN_RUNS:
        used = any(v.model == run for n in names for v in plan[n].variants)
        if used and finished_ckpt(Path(cfg["runs_dir"]), run, cfg["train_step_file"]) is None:
            jobs[run] = sbatch([*common, f"--time={s['train_time']}", "scripts/slurm/train.sbatch",
                                "--set", f"data.root={cfg['data_root']}"], {"CONFIG": f"configs/train/{run}.yaml"})
    for name in names:
        deps = [jobs[v.model] for v in plan[name].variants if v.model in jobs]
        cmd = shlex.join(["python", "scripts/run_ablations.py", "eval", "--config", str(config_path),
                          *(a for o in overrides for a in ("--set", o)), "--only", name])
        sbatch([*common, f"--time={s['eval_time']}", *([f"--dependency=afterok:{':'.join(deps)}"] if deps else []),
                "scripts/slurm/eval.sbatch"], {"CMD": cmd})


def _show(argv: list[str], env: dict[str, str]) -> str:
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()) + " " + shlex.join(["sbatch", *argv])


def _sbatch(argv: list[str], env: dict[str, str]) -> str:
    out = subprocess.run(["sbatch", "--parsable", *argv], env={**os.environ, **env}, check=True,
                         capture_output=True, text=True)
    job = out.stdout.strip().split(";")[0]
    print(f"submitted {job}: {_show(argv, env)}")
    return job


def _dry_sbatch(argv: list[str], env: dict[str, str]) -> str:
    print(_show(argv, env))
    return f"<{Path(env['CONFIG']).stem}>" if "CONFIG" in env else "<eval>"


# --- Report ----------------------------------------------------------------------------------


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _rollout(d: Path) -> dict | None:
    """The one model entry of an eval_rollouts metrics.json, plus its trajectories."""
    result = _read(d / "metrics.json")
    return None if result is None else {**next(iter(result["models"].values())), "trajectories": result["trajectories"]}


def _sensitivity(d: Path) -> float | None:
    path = next(d.glob("*/sensitivity.json"), None)
    return None if path is None else next(r["sensitivity"] for r in _read(path)["rows"] if r["w"] is not None)


def _counterfactual(d: Path) -> dict | None:
    """{"model": ..., "real": ..., "branches": ...} from an eval_counterfactual metrics.json."""
    result = _read(d / "metrics.json")
    if result is None:
        return None
    model = next(v for k, v in result["results"].items() if k != "real")
    return {"model": model, "real": result["results"]["real"], "branches": result["branches"]}


def _pm(entry: dict | None, metric: str, h: int, digits: int) -> str:
    if entry is None:
        return "not run"
    m = entry["metrics"].get(metric)
    if m is None or h > len(m["mean"]):
        return "—"
    return f"{m['mean'][h - 1]:.{digits}f} ± {m['ci95'][h - 1]:.{digits}f}"


def _signed(x: float) -> str:
    return "—" if x != x else f"{x:+.3f}".replace("-", "−")  # NaN: the detector never found the player


def _control_cells(c: dict, sensitivity: str, real: bool = False) -> list[str]:
    r = c["real"] if real else c["model"]
    n_ro = c["model"]["n_real_ordered"]
    ordered = f"{n_ro}/{n_ro}" if real else f"{round(r['ordering_accuracy_real_ordered'] * n_ro)}/{n_ro}"
    idm = r.get("idm")
    return [sensitivity, f"{r['ordering_accuracy']:.3f}", ordered, *(_signed(r["dx_per_step"][p]) for p in
            ("LEFT", "NOOP", "RIGHT")), f"{r['fire_response']['p']:.3f}",
            *((f"{idm['move']:.3f}", f"{idm['fire']:.3f}") if idm else ("—", "—")),
            "" if real else f"{r['seconds']:.0f}"]


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _same(values: list, what: str) -> str:
    if len(values) < 2:
        return ""
    if all(v == values[0] for v in values):
        return f"All {what} are identical across variants."
    return f"**Warning:** the variants use different {what}; compare them with care."


def report(cfg: dict) -> Path:
    """ablation_results.md and one horizon plot per ablation in figures_dir, from the eval outputs."""
    from wm.eval.plots import plot_horizon

    out, figures = Path(cfg["out_dir"]), Path(cfg["figures_dir"])
    T, horizons = int(cfg["rollouts"]["T"]), [int(h) for h in cfg["table_horizons"] if h <= int(cfg["rollouts"]["T"])]
    lines = [
        "# CP6-C ablations", "",
        f"Generated by `python scripts/run_ablations.py report --config configs/eval/ablations.yaml` from `{out}`. "
        "Every eval uses EMA weights, inference ctx_level 0, sampler seed 0 and, unless the ablation varies them, "
        f"Euler N={cfg['num_steps']} and w = {cfg['cfg_scale']:g} (D11). Rollouts: {cfg['rollouts']['n']} data/eval "
        f"trajectories, T = {T}, mean ± 95% CI. Sensitivity: mean |LEFT − RIGHT| (8-bit) in the player band on "
        f"{cfg['sensitivity']['n']} val windows (CP5-C). Counterfactuals: {cfg['counterfactual']['n']} data/eval "
        "branches, constant action programs, against the real emulator (CP5-A).", ""]
    for name, ablation in ablations(cfg).items():
        d = out / name
        rolls = {v.slug: _rollout(d / "rollouts" / v.slug) for v in ablation.variants}
        cfs = {v.slug: _counterfactual(d / "counterfactual" / v.slug) for v in ablation.variants[1:]}
        lines += [f"## {name}", "", ablation.note, "", f"Rollouts (figure `ablation_{name}.png`):", "",
                  _row(["Variant", *(f"PSNR h={h}" for h in horizons), *(f"LPIPS h={h}" for h in horizons), "eval s"]),
                  _row(["---"] * (2 * len(horizons) + 2))]
        for v in ablation.variants:
            r = rolls[v.slug]
            lines.append(_row([v.label, *(_pm(r, "psnr", h, 2) for h in horizons),
                               *(_pm(r, "lpips", h, 3) for h in horizons), "" if r is None else f"{r['seconds']:.0f}"]))
        lines += ["", _same([r["trajectories"] for r in rolls.values() if r], "rollout trajectories"), "",
                  f"Control (sensitivity on data/{ablation.data} val):", "",
                  _row(["Variant", "LEFT/RIGHT sensitivity", "ordered (all)", "ordered (real-ordered)", "Δx/step LEFT",
                        "NOOP", "RIGHT", "fire response", "IDM move", "IDM fire", "eval s"]),
                  _row(["---"] * 11)]
        first = next((c for c in cfs.values() if c), None)
        if first:
            lines.append(_row(["real emulator", *_control_cells(first, "—", real=True)]))
        for v in ablation.variants[1:]:
            s = _sensitivity(d / "sensitivity" / v.slug)
            s = "not run" if s is None else f"{s:.3f}"
            c = cfs[v.slug]
            lines.append(_row([v.label, *(_control_cells(c, s) if c else [s, *["not run"] * 8, ""])]))
        lines += ["", _same([c["branches"] for c in cfs.values() if c], "counterfactual branches"), ""]
        curves = {v.label: rolls[v.slug]["metrics"] for v in ablation.variants if rolls[v.slug]}
        if curves:
            plot_horizon(figures / f"ablation_{name}.png", curves)
    path = figures / "ablation_results.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["submit", "eval", "report"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key=value override")
    parser.add_argument("--only", nargs="+", choices=ABLATIONS, help="ablations to submit or evaluate (default all)")
    parser.add_argument("--dry-run", action="store_true", help="submit: print the sbatch commands, submit nothing")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    names = args.only or list(ABLATIONS)
    if args.command == "submit":
        submit(cfg, args.config, args.overrides, names, _dry_sbatch if args.dry_run else _sbatch)
    elif args.command == "eval":
        run_evals(cfg, names)
    else:
        print(f"Wrote {report(cfg)}")


if __name__ == "__main__":
    main()
