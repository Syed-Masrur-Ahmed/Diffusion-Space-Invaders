"""The tables and horizon figures of docs/results.md, built from committed result files.

    python scripts/final_report.py write --config configs/eval/final.yaml   # fill the tables, draw the figures
    python scripts/final_report.py check --config configs/eval/final.yaml   # exit 1 if a table is stale

Each table in results.md sits between `<!-- table: <name> -->` and `<!-- /table -->`; `write` replaces what is
between the markers and leaves the prose alone. The `report` section of the config lists every row's source
file, so each number in results.md comes from a file in git and a command that rewrites it. Sources that do not
exist yet (GPU jobs in scripts/slurm/final_runs.sh) print as "not run yet".
"""

import argparse
import json
import re
import sys
from pathlib import Path

from wm.config import load_config
from wm.eval.plots import plot_horizon

TAG = re.compile(r"^\d{8}-\d{4}_(.+?)_ckpt[^@]*(@ctx\d+)?$")  # <stamp>_<run>_ckpt_<step>[@ctx<level>]
BLOCK = re.compile(r"(<!-- table: (\S+) -->\n).*?(<!-- /table -->)", re.S)


def run_name(tag: str) -> str:
    """The run name inside a model tag: final for 20261118-0501_final_ckpt_last@ctx0; other tags unchanged."""
    m = TAG.match(tag)
    return m.group(1) if m else tag.split("@")[0]


def load(source: str) -> dict | None:
    """The result dict a source names (path, or path::run inside a multi-model file); None if the file is missing."""
    path, _, run = source.partition("::")
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    if run:
        models = data.get("results", data.get("models"))
        hits = [v for k, v in models.items() if run_name(k) == run]
        if len(hits) != 1:
            raise KeyError(f"{source}: {len(hits)} models named {run} in {sorted(models)}")
        return hits[0]
    if "models" in data and "trajectories" in data and "bands" not in data:  # eval_rollouts.py: one model per file
        if len(data["models"]) != 1:
            raise ValueError(f"{source}: expected one model, found {sorted(data['models'])}")
        return next(iter(data["models"].values()))
    return data


def _pm(mean: float, ci: float, digits: int) -> str:
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _missing(name: str, source: str, width: int) -> list[str]:
    return [name, f"not run yet (`{source.partition('::')[0]}`)"] + [""] * (width - 2)


def single_step_table(rows: dict[str, str]) -> str:
    """Teacher-forced PSNR, SSIM and LPIPS, mean ± 95% CI over windows."""
    header = ["Model", "Windows", "PSNR (dB)", "SSIM", "LPIPS"]
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        m = r["metrics"]
        out.append([name, str(r["n"]), _pm(m["psnr"]["mean"], m["psnr"]["ci95"], 2),
                    _pm(m["ssim"]["mean"], m["ssim"]["ci95"], 4), _pm(m["lpips"]["mean"], m["lpips"]["ci95"], 4)])
    return _table(header, out)


def rollout_table(rows: dict[str, str], metric: str, horizons: list[int]) -> str:
    """One metric at each horizon, mean ± 95% CI over trajectories."""
    header = ["Model"] + [f"h={h}" for h in horizons]
    digits = 2 if metric == "psnr" else 4
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        c = r["metrics"][metric]
        out.append([name] + [_pm(c["mean"][h - 1], c["ci95"][h - 1], digits) if h <= len(c["mean"]) else "-"
                             for h in horizons])
    return _table(header, out)


def counterfactual_table(rows: dict[str, str]) -> str:
    """Controllability: ordered branches, displacement per step, fire response, IDM agreement."""
    header = ["Model", "Ordered branches", "Δx LEFT", "Δx NOOP", "Δx RIGHT", "Fire response (no-fire)",
              "IDM move", "IDM fire"]
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        if "n_real_ordered" in r:
            ordered = f"{round(r['ordering_accuracy_real_ordered'] * r['n_real_ordered'])}/{r['n_real_ordered']} real-ordered"
        else:  # the emulator itself: how many branches it orders at all
            n = r["fire_response"]["n"] // 3  # 3 fire programs per branch
            ordered = f"{round(r['ordering_accuracy'] * n)}/{n} branches"
        dx = r["dx_per_step"]
        idm = r.get("idm") or {}
        out.append([name, ordered, *(f"{dx[p]:+.3f}" for p in ("LEFT", "NOOP", "RIGHT")),
                    f"{r['fire_response']['p']:.3f} ({r['no_fire_response']['p']:.3f})",
                    *(f"{idm[k]:.3f}" if k in idm else "-" for k in ("move", "fire"))])
    return _table(header, out)


def events_table(rows: dict[str, str]) -> str:
    """E9: real hits and life losses reproduced within the match window, alien-count and player errors."""
    header = ["Model", "Hits matched", "False hits / 100 steps", "Deaths matched", "Alien error h=20",
              "h=50", "h=200", "Player x error h=50 (px)"]
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        hits, deaths, al = r["hits"], r["deaths"], r["alien_abs_error"]
        px = r["player_x_abs_error"]["50"]
        out.append([name, f"{round(hits['recall'] * hits['real'])}/{hits['real']} ({hits['recall']:.0%})",
                    f"{hits['false_per_100_steps']:.2f}", f"{round(deaths['recall'] * deaths['real'])}/{deaths['real']}",
                    *(f"{al[h]:.2f}" for h in ("20", "50", "200")), "-" if px is None else f"{px:.2f}"])
    return _table(header, out)


def nn_table(rows: dict[str, str]) -> str:
    """E9 memorization: median RMSE (0-255) to the nearest training frame, generated / real, per horizon."""
    header, out = None, []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, 2))
            continue
        hs = list(r)
        header = header or ["Model"] + [f"h={h} generated / real" for h in hs]
        out.append([name] + [f"{r[h]['generated']['median_nn_rmse']:.2f} / {r[h]['real']['median_nn_rmse']:.2f}"
                             for h in hs])
    return _table(header or ["Model", "Result"], out)


def speed_table(rows: dict[str, str]) -> str:
    """bench_sampling.py: batch-1 frames/s per device and Euler step count, teacher-forced quality."""
    header = ["Model", "Device", "Euler N", "Frames/s", "PSNR (dB)", "LPIPS"]
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        for row in r["rows"]:
            if row["method"] == "euler":
                q = [f"{row[k]:.{d}f}" if row.get(k) is not None else "-" for k, d in (("psnr", 2), ("lpips", 4))]
                out.append([name, row["device"], str(row["num_steps"]), f"{row['steps_per_s']:.1f}", *q])
    return _table(header, out)


def gallery_table(rows: dict[str, str]) -> str:
    """final_gallery.py: LPIPS, alien-count errors and laser errors per horizon band."""
    header = ["Model", "Horizons", "LPIPS", "Alien error (signed)", "Vanished ≥ 1", "Hallucinated ≥ 1",
              "Real laser frames", "Laser missed", "Phantom laser"]
    out = []
    for name, src in rows.items():
        r = load(src)
        if r is None:
            out.append(_missing(name, src, len(header)))
            continue
        for band, s in r["bands"].items():
            out.append([name, band, f"{s['lpips']:.4f}", f"{s['alien_signed_error']:+.2f}",
                        f"{s['vanished_frac']:.1%}", f"{s['hallucinated_frac']:.1%}", str(s["laser_real_frames"]),
                        f"{s['laser_missed']:.1%}", f"{s['laser_phantom']:.2%}"])
    return _table(header, out)


def tables(cfg: dict) -> dict[str, str]:
    """{marker name: markdown table} for every table in results.md."""
    hs = list(cfg["horizons"])
    out = {"single_step_test": single_step_table(cfg["single_step_test"]),
           "single_step_val": single_step_table(cfg["single_step_val"]),
           "single_step_k8": single_step_table(cfg["single_step_k8"])}
    for split in ("test", "val", "k8"):
        for metric in ("psnr", "ssim", "lpips"):
            out[f"rollouts_{split}.{metric}"] = rollout_table(cfg[f"rollouts_{split}"], metric, hs)
    out["counterfactual_test"] = counterfactual_table(cfg["counterfactual_test"])
    out["events_val"] = events_table(cfg["events_val"])
    out["nn_val"] = nn_table(cfg["nn_val"])
    out["speed"] = speed_table(cfg["speed"])
    out["gallery"] = gallery_table(cfg["gallery"])
    return out


def fill(text: str, generated: dict[str, str]) -> str:
    """results.md text with every marked table replaced; every generated table must have a marker."""
    missing = set(generated) - {m.group(2) for m in BLOCK.finditer(text)}
    if missing:
        raise KeyError(f"results.md has no marker for tables {sorted(missing)}")
    return BLOCK.sub(lambda m: m.group(1) + generated[m.group(2)] + "\n" + m.group(3)
                     if m.group(2) in generated else m.group(0), text)


def figures(cfg: dict) -> list[Path]:
    """Horizon curves (PSNR, SSIM, LPIPS) of each rollout table's available models."""
    written = []
    for fname, table in cfg["figures"].items():
        curves = {name: r["metrics"] for name, src in cfg[table].items() if (r := load(src)) is not None}
        if curves:
            path = Path(cfg["fig_dir"]) / fname
            plot_horizon(path, curves)
            written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["write", "check"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key=value override")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)["report"]
    md = Path(cfg["results_md"])
    text = md.read_text()
    new = fill(text, tables(cfg))
    if args.mode == "check":
        if new != text:
            print(f"{md} is stale: run `python scripts/final_report.py write --config {args.config}`")
            return 1
        print(f"{md} is up to date")
        return 0
    md.write_text(new)
    print(f"Wrote the tables in {md} and " + ", ".join(str(p) for p in figures(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
