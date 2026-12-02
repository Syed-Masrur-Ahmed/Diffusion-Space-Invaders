"""Export a checkpoint as a one-call-per-frame ONNX graph for the browser demo, and check it (web spike).

    python scripts/export_onnx.py --ckpt runs/<run>/checkpoints/ckpt_last.pt --out web/models/m1.onnx \
        --fp16 --scenarios demo/scenarios.json

The graph is the whole sampler for one frame: frame(noise, context, actions) with the Euler steps on the
Karras sigmas unrolled (--steps, default 2 as in D11) and the EDM denoiser (EMA weights) inside, batch 1, ctx_level 0,
CFG w = 1. `noise` is a standard normal (1,C,H,W); the graph scales it by sigma_max, as
wm.diffusion.sampler.sample does, so the same noise gives the same frame as WorldModel.predict_next.
With --fp16 it also writes <out stem>_fp16.onnx (float16 weights and math, float32 inputs and outputs).
With --scenarios it writes web/scenarios.json (the demo scenarios: base64 uint8 frames (K,H,W,3) and actions).
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_scenarios import load_scenario  # noqa: E402
from wm.data.schema import NUM_ACTIONS  # noqa: E402
from wm.diffusion.sampler import karras_sigmas  # noqa: E402
from wm.inference import WorldModel  # noqa: E402

# Kept in float32 in the fp16 graph: normalization and the noise-level embedding lose too much in fp16,
# and Resize needs float32 scales.
FP32_OPS = ["InstanceNormalization", "Log", "Sin", "Cos", "Pow", "Sqrt", "Reciprocal", "Resize"]


class Frame(nn.Module):
    """One generated frame: Euler steps from sigma_max * noise to 0, denoiser preconditioning included."""

    def __init__(self, model: WorldModel, num_steps: int) -> None:
        super().__init__()
        self.denoiser = model.denoiser
        s = model.sampler
        self.sigmas = karras_sigmas(num_steps, s.sigma_min, s.sigma_max, s.rho).tolist()

    def forward(self, noise: Tensor, context: Tensor, actions: Tensor) -> Tensor:
        level = torch.zeros_like(actions)
        x = noise * self.sigmas[0]
        for s0, s1 in zip(self.sigmas[:-1], self.sigmas[1:]):  # unrolled: python floats
            D = self.denoiser.denoise(x, torch.full((1,), s0), context, actions, level)
            x = x + (s1 - s0) * (x - D) / s0
        return x.clamp(-1, 1)


def to_fp16(src: Path, dst: Path) -> None:
    """float16 copy of a float32 graph, keeping float32 inputs/outputs and FP32_OPS."""
    from onnxconverter_common import float16

    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, op_block_list=FP32_OPS)
    onnx.save(model, str(dst))


def check(path: Path, model: WorldModel, inputs: list[np.ndarray], seed_noise: int, num_steps: int,
          n_time: int = 20) -> None:
    """Max difference to WorldModel.predict_next with the same noise, and CPU frames/s in onnxruntime."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    noise, context, actions = inputs
    out = sess.run(None, {"noise": noise, "context": context, "actions": actions})[0]
    K, C, H, W = model.K, model.C, model.H, model.W
    ref = model.predict_next(torch.from_numpy(context).view(1, K, C, H, W), torch.from_numpy(actions), num_steps=num_steps,
                             generator=torch.Generator().manual_seed(seed_noise)).numpy()
    diff = np.abs(out - ref)
    t = time.time()
    for _ in range(n_time):
        sess.run(None, {"noise": noise, "context": context, "actions": actions})
    print(f"{path.name} ({path.stat().st_size / 1e6:.1f} MB): max |onnx - predict_next| = {diff.max() * 127.5:.3f} "
          f"uint8 levels (mean {diff.mean() * 127.5:.4f}); onnxruntime CPU {n_time / (time.time() - t):.1f} frames/s")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2, help="Euler steps baked into the graph")
    p.add_argument("--fp16", action="store_true", help="also write <out stem>_fp16.onnx")
    p.add_argument("--scenarios", type=Path, help="demo/scenarios.json, also exported for the browser")
    args = p.parse_args(argv)

    model = WorldModel.from_checkpoint(args.ckpt, device="cpu", channels_last=False)
    K, C, H, W = model.K, model.C, model.H, model.W
    net = Frame(model, num_steps=args.steps).eval()
    seed_noise = 1
    noise = torch.randn(1, C, H, W, generator=torch.Generator().manual_seed(seed_noise))  # what predict_next draws
    if args.scenarios:  # check on a real scenario context
        s = load_scenario(json.loads(args.scenarios.read_text())[0], K)
        context = torch.from_numpy(s.frames).movedim(-1, 1).float().reshape(1, K * C, H, W) / 127.5 - 1
        actions = torch.tensor([[*s.actions.tolist(), 2]])
    else:
        context = torch.rand(1, K * C, H, W, generator=torch.Generator().manual_seed(0)) * 2 - 1
        actions = (torch.arange(K) % NUM_ACTIONS)[None]  # any K actions
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (noise, context, actions), args.out, input_names=["noise", "context", "actions"],
                      output_names=["frame"], opset_version=18, dynamo=True, external_data=False)
    inputs = [noise.numpy(), context.numpy(), actions.numpy()]
    check(args.out, model, inputs, seed_noise, args.steps)
    if args.fp16:
        fp16 = args.out.with_name(args.out.stem + "_fp16.onnx")
        to_fp16(args.out, fp16)
        check(fp16, model, inputs, seed_noise, args.steps)

    if args.scenarios:
        out = []
        for e in json.loads(args.scenarios.read_text()):
            s = load_scenario(e, K)
            out.append({"name": s.name, "frames": base64.b64encode(s.frames.tobytes()).decode(), "actions": s.actions.tolist()})
        path = args.out.parent.parent / "scenarios.json"
        path.write_text(json.dumps({"K": K, "C": C, "H": H, "W": W, "scenarios": out}))
        print(f"wrote {path} ({len(out)} scenarios, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
