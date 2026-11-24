"""Export a checkpoint's EMA denoiser to ONNX for the browser demo, and check it against PyTorch (web spike).

    python scripts/export_onnx.py --ckpt runs/<run>/checkpoints/ckpt_last.pt --out web/models/m1.onnx

The graph is the full EDM denoiser D(x; sigma, context, actions, ctx_level), preconditioning included,
for batch 1. The sampler loop (Karras sigmas, Euler steps) runs in JavaScript. Also writes
web/scenarios.json (the demo scenarios as uint8 frames and actions) when --scenarios is given.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_scenarios import load_scenario  # noqa: E402
from wm.diffusion.sampler import karras_sigmas  # noqa: E402
from wm.inference import WorldModel  # noqa: E402


class Denoise(nn.Module):
    """D(x, sigma, context, actions, ctx_level) with context flattened to (1, K*C, H, W)."""

    def __init__(self, model: WorldModel) -> None:
        super().__init__()
        self.denoiser = model.denoiser

    def forward(self, x: Tensor, sigma: Tensor, context: Tensor, actions: Tensor, ctx_level: Tensor) -> Tensor:
        return self.denoiser.denoise(x, sigma, context, actions, ctx_level)


def euler(run, x: np.ndarray, sigmas: list[float], context: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """The sampler loop as the browser runs it (wm.diffusion.sampler.sample, Euler, w = 1)."""
    level = np.zeros_like(actions)
    for s0, s1 in zip(sigmas[:-1], sigmas[1:]):
        D = run(x, np.array([s0], np.float32), context, actions, level)
        x = x + (s1 - s0) * (x - D) / s0
    return np.clip(x, -1, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, help="demo/scenarios.json, also exported for the browser")
    args = p.parse_args()

    model = WorldModel.from_checkpoint(args.ckpt, device="cpu", channels_last=False)
    K, C, H, W = model.K, model.C, model.H, model.W
    net = Denoise(model).eval()
    g = torch.Generator().manual_seed(0)
    inputs = (torch.randn(1, C, H, W, generator=g), torch.tensor([0.7]), torch.rand(1, K * C, H, W, generator=g) * 2 - 1,
              torch.tensor([[2, 3, 1, 4]])[:, :K], torch.zeros(1, K, dtype=torch.long))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    torch.onnx.export(net, inputs, args.out, input_names=["x", "sigma", "context", "actions", "ctx_level"],
                      output_names=["denoised"], opset_version=18, dynamo=True, external_data=False)
    print(f"exported {args.out} ({args.out.stat().st_size / 1e6:.1f} MB) in {time.time() - t:.0f} s")

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])

    def run_onnx(x, sigma, context, actions, level):
        return sess.run(None, {"x": x, "sigma": sigma, "context": context, "actions": actions, "ctx_level": level})[0]

    def run_torch(x, sigma, context, actions, level):
        with torch.inference_mode():
            return net(*(torch.from_numpy(a) for a in (x, sigma, context, actions, level))).numpy()

    # One denoiser call at several noise levels.
    np_in = [a.numpy() for a in inputs]
    for s in (5.0, 0.7, 0.002):
        np_in[1] = np.array([s], np.float32)
        diff = np.abs(run_onnx(*np_in) - run_torch(*np_in)).max()
        print(f"denoiser sigma={s}: max |onnx - torch| = {diff:.2e}")

    # A whole 2-step frame from the same starting noise, compared with the PyTorch sampler.
    sigmas = karras_sigmas(model.sampler.num_steps, model.sampler.sigma_min, model.sampler.sigma_max,
                           model.sampler.rho).tolist()
    x0 = (sigmas[0] * torch.randn(1, C, H, W, generator=torch.Generator().manual_seed(1))).numpy()
    ctx, act = np_in[2], np_in[3]
    a = euler(run_onnx, x0, sigmas, ctx, act)
    ref = model.predict_next(torch.from_numpy(ctx).view(1, K, C, H, W), torch.from_numpy(act),
                             generator=torch.Generator().manual_seed(1)).numpy()
    print(f"2-step frame: max |onnx loop - WorldModel.predict_next| = {np.abs(a - ref).max():.2e} "
          f"(in uint8 levels: {np.abs(a - ref).max() * 127.5:.3f})")

    n = 20
    t = time.time()
    for _ in range(n):
        euler(run_onnx, x0, sigmas, ctx, act)
    print(f"onnxruntime CPU (python): {n / (time.time() - t):.1f} frames/s at {len(sigmas) - 1} steps")

    if args.scenarios:
        entries = json.loads(args.scenarios.read_text())
        out = []
        for e in entries:
            s = load_scenario(e, K)
            out.append({"name": s.name, "frames": s.frames.reshape(-1).tolist(), "actions": s.actions.tolist()})
        path = args.out.parent.parent / "scenarios.json"
        path.write_text(json.dumps({"K": K, "C": C, "H": H, "W": W, "sigmas": sigmas, "scenarios": out}))
        print(f"wrote {path} ({len(out)} scenarios, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
