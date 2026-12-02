"""Failure-case gallery: drift, vanished or hallucinated aliens, and laser errors in model rollouts.

    python scripts/final_gallery.py --config configs/eval/final.yaml \
        --set gallery.model=runs/20261118-0501_final/checkpoints/ckpt_last.pt

Rolls the model out on the eval trajectories exactly as eval_rollouts.py does (same episodes, rows, seed), scores
every generated frame against the real one with the E9 and controllability pixel detectors, and shows the worst cases:
- drift: the trajectories with the highest mean LPIPS, at fixed horizons;
- aliens: the frames whose alien count is furthest below (vanished) or above (hallucinated) the real one;
- laser: the earliest frames where the real game shows a laser in the launch zone and the model does not
  (missed), or the reverse (phantom).
Writes <out_dir>/final_gallery.json (rates per horizon band, example positions) and
final_gallery_{drift,aliens,laser}.png, where each pair of rows is real above generated.
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for the sibling eval scripts

from eval_rollouts import to_model_frames  # noqa: E402
from m2_errors import _stack, _strip, alien_count  # noqa: E402
from wm.config import load_config  # noqa: E402
from wm.eval.baselines import CopyLastFrame  # noqa: E402
from wm.eval.detectors import laser_present, to_uint8_frames  # noqa: E402
from wm.eval.rollout import Trajectories, horizon_metrics, load_trajectories, rollout  # noqa: E402
from wm.inference import WorldModel  # noqa: E402


def per_frame(frames: np.ndarray, detector) -> np.ndarray:
    """(n, T) detector values of uint8 (n, T, H, W, 3) frames."""
    return np.stack([detector(f) for f in frames])


def pick(score: np.ndarray, mask: np.ndarray, k: int) -> list[tuple[int, int]]:
    """Up to k (trajectory, t), at most one per trajectory: each trajectory's best masked t, best trajectories first."""
    s = np.where(mask, score, -np.inf)
    t = s.argmax(1)
    best = s[np.arange(len(s)), t]
    order = [b for b in np.argsort(-best, kind="stable") if np.isfinite(best[b])]
    return [(int(b), int(t[b])) for b in order[:k]]


def band_stats(lpips: np.ndarray, alien_err: np.ndarray, real_laser: np.ndarray, gen_laser: np.ndarray,
               lo: int, hi: int) -> dict:
    """Rates over horizons lo..hi (1-based, inclusive) of (n, T) per-frame values."""
    sl = slice(lo - 1, hi)
    e, r, g = alien_err[:, sl], real_laser[:, sl], gen_laser[:, sl]
    return {"lpips": float(lpips[:, sl].mean()), "alien_signed_error": float(e.mean()),
            "alien_abs_error": float(np.abs(e).mean()), "vanished_frac": float((e <= -1).mean()),
            "hallucinated_frac": float((e >= 1).mean()), "laser_real_frames": int(r.sum()),
            "laser_missed": float((r & ~g).sum() / max(r.sum(), 1)),
            "laser_phantom": float((g & ~r).sum() / max((~r).sum(), 1))}


def generate(cfg: dict, device: torch.device) -> tuple[Trajectories, np.ndarray, np.ndarray, np.ndarray]:
    """(trajectories, real targets, generated frames, LPIPS): uint8 (n, T, H, W, 3) and (n, T); index t is h = t + 1."""
    T, bs = int(cfg["T"]), int(cfg["batch_size"])
    copy_last = cfg["model"] == "copy_last"
    model = CopyLastFrame(int(cfg["K"]), 3, 0, 0) if copy_last else WorldModel.from_checkpoint(cfg["model"], device=device)
    K = model.K
    traj = load_trajectories(cfg["dataset_dirs"], int(cfg["n"]), K + T, int(cfg["start"]))
    H, W = traj.frames.shape[2:4]
    if copy_last:
        model.H, model.W = H, W  # its frame size is only known once the data is loaded
    elif (model.H, model.W) != (H, W):
        raise ValueError(f"model frames are {model.H}x{model.W}, dataset frames are {H}x{W}")
    real = traj.frames[:, K:K + T]
    generator = torch.Generator().manual_seed(int(cfg["seed"]))  # CPU, so results match across devices (D21)
    gens, lp = [], []
    for i in range(0, len(real), bs):
        x = to_model_frames(traj.frames[i:i + bs, :K + T], model.C == 1).to(device)
        a = torch.from_numpy(traj.actions[i:i + bs, :K + T - 1]).to(device)
        g = rollout(model, x[:, :K], a, T, num_steps=cfg["num_steps"], cfg_scale=cfg["cfg_scale"], ctx_level=0,
                    generator=generator)
        lp.append(horizon_metrics(g, x[:, K:], ["lpips"])["lpips"].numpy())
        gens.append(to_uint8_frames(g))
    return traj, real, np.concatenate(gens), np.concatenate(lp)


def run(cfg: dict, device: torch.device) -> tuple[dict, dict[str, np.ndarray]]:
    """(final_gallery.json dict, {kind: figure}) for cfg's model on its trajectories."""
    traj, real, gen, lpips = generate(cfg, device)
    T = real.shape[1]
    alien_err = per_frame(gen, alien_count) - per_frame(real, alien_count)
    real_laser, gen_laser = per_frame(real, laser_present), per_frame(gen, laser_present)
    k = int(cfg["n_examples"])
    tt = np.broadcast_to(np.arange(T), alien_err.shape)
    examples = {
        "drift": pick(np.broadcast_to(lpips.mean(1, keepdims=True), lpips.shape), tt == 0, k),
        "vanished": pick(-alien_err, alien_err <= -1, k),
        "hallucinated": pick(alien_err, alien_err >= 1, k),
        "laser_missed": pick(-tt, real_laser & ~gen_laser, k),  # earliest first: least explained by drift
        "laser_phantom": pick(-tt, gen_laser & ~real_laser, k),
    }

    def rows(picks: list[tuple[int, int]], steps) -> list[np.ndarray]:
        out = []
        for b, t in picks:
            s = [min(max(x, 0), T - 1) for x in steps(t)]
            out += [_strip([real[b, j] for j in s], int(cfg["scale"])), _strip([gen[b, j] for j in s], int(cfg["scale"]))]
        return out

    around = lambda t: [t + d for d in cfg["offsets"]]  # noqa: E731
    figures = {"drift": rows(examples["drift"], lambda t: [h - 1 for h in cfg["drift_horizons"]]),
               "aliens": rows(examples["vanished"], around) + rows(examples["hallucinated"], around),
               "laser": rows(examples["laser_missed"], around) + rows(examples["laser_phantom"], around)}
    result = {"model": str(cfg["model"]), "dataset_dirs": [str(d) for d in cfg["dataset_dirs"]],
              "trajectories": traj.episodes, "start": int(cfg["start"]), "T": T, "num_steps": cfg["num_steps"],
              "cfg_scale": cfg["cfg_scale"], "seed": int(cfg["seed"]),
              "bands": {f"{lo}-{hi}": band_stats(lpips, alien_err, real_laser, gen_laser, lo, min(hi, T))
                        for lo, hi in cfg["bands"] if lo <= T},
              "examples": {kind: [{"trajectory": b, "h": t + 1} for b, t in p] for kind, p in examples.items()}}
    return result, {kind: _stack(r) for kind, r in figures.items() if r}


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key=value override")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)["gallery"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result, figures = run(cfg, device)
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_gallery.json").write_text(json.dumps(result, indent=2))
    for kind, image in figures.items():
        iio.imwrite(out_dir / f"final_gallery_{kind}.png", image)
    for band, s in result["bands"].items():
        print(f"h {band}: " + ", ".join(f"{k} {v:.4g}" for k, v in s.items()))
    print(f"Wrote {out_dir / 'final_gallery.json'} and {len(figures)} figures")
    return out_dir


if __name__ == "__main__":
    main()
