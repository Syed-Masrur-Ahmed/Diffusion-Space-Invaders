"""Start a longer-context fine-tune: turn a trained U-Net checkpoint into step 0 of a new run with a larger K.

    python scripts/widen_context.py --config configs/train/ft_k8_pilot.yaml --from runs/<run>/checkpoints/ckpt_0050000.pt
    python scripts/train.py --config configs/train/ft_k8_pilot.yaml --resume auto    # continues that run from step 0

The new run is runs/<stamp>_<name>/ with checkpoints/ckpt_last.pt at step 0: the old weights (model and EMA) in a
K-frame network, a fresh optimizer and schedule (so warmup runs again). The K-dependent weights are `conv_in`
(context channels), `emb.action_pos`, `emb.action` and `emb.level`. Context frames and actions are ordered oldest
first, so the old weights go to the newest K_old slots and the extra, older slots start at zero: at step 0 the
network ignores the extra frames and predicts exactly what the old one did. Gradients still reach the zero weights.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wm.inference import FRAME_SIZE  # noqa: E402
from wm.train.trainer import (RunConfig, build_net, load_run_config, lr_factor, new_run_dir,  # noqa: E402
                              rng_states, seed_everything)


def _pad_front(t: Tensor, dim: int, old: int, new: int, block: int) -> Tensor:
    """`t` with `(new - old) * block` zeros inserted at the start of the K-ordered span of `dim`."""
    shape = list(t.shape)
    shape[dim] = (new - old) * block
    return torch.cat([t.new_zeros(shape), t], dim=dim)


def widen_state(state: dict[str, Tensor], C: int, k_old: int, k_new: int) -> dict[str, Tensor]:
    """A UNet state dict for K=`k_new` that computes the same function as `state` (K=`k_old`) on the newest frames."""
    if k_new < k_old:
        raise ValueError(f"can only widen the context, got K {k_old} -> {k_new}")
    out = dict(state)
    w = state["conv_in.weight"]  # in channels: x (C), context (k_old * C, oldest first), then any action planes
    out["conv_in.weight"] = torch.cat([w[:, :C], _pad_front(w[:, C:C + k_old * C], 1, k_old, k_new, C),
                                       w[:, C + k_old * C:]], dim=1)
    out["emb.action_pos"] = _pad_front(state["emb.action_pos"], 0, k_old, k_new, 1)
    for name in ("emb.action.weight", "emb.level.weight"):
        w = state[name]
        out[name] = _pad_front(w, 1, k_old, k_new, w.shape[1] // k_old)
    return out


def widen_checkpoint(src: dict, cfg: RunConfig) -> dict:
    """Step-0 trainer checkpoint for `cfg` (K = cfg.data.K) from a trained checkpoint `src` with a smaller K."""
    if cfg.model.arch != "unet":
        raise ValueError(f"widening needs model.arch 'unet', got {cfg.model.arch!r}")
    k_old = src["config"]["data"]["K"]
    C = src["model"]["conv_in.weight"].shape[1] // (k_old + 1)
    seed_everything(cfg.seed)
    net = build_net(cfg.model, C, cfg.data.K, FRAME_SIZE)
    net.load_state_dict(widen_state(src["ema"], C, k_old, cfg.data.K))  # strict: checks keys and shapes
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(widen_state(src["model"], C, k_old, cfg.data.K))
    t = cfg.train
    opt = torch.optim.AdamW(net.parameters(), lr=t.lr, betas=tuple(t.betas), weight_decay=t.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, t.warmup_steps, t.steps, t.lr_schedule))
    return {"model": net.state_dict(), "ema": ema, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "step": 0, "config": dataclasses.asdict(cfg), "rng_states": rng_states()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="train config of the new run (its data.K is the new K)")
    parser.add_argument("--from", dest="src", required=True, help="checkpoint to start from")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="key=value override")
    args = parser.parse_args(argv)
    cfg = load_run_config(args.config, args.overrides)
    ckpt = widen_checkpoint(torch.load(args.src, map_location="cpu", weights_only=False), cfg)
    run_dir = new_run_dir(Path(cfg.train.runs_dir), cfg.name)
    torch.save(ckpt, run_dir / "checkpoints/ckpt_last.pt")
    (run_dir / "init_from.txt").write_text(f"{args.src}\n")
    print(f"wrote {run_dir}/checkpoints/ckpt_last.pt (step 0, K {ckpt['config']['data']['K']}) from {args.src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
