"""scripts/widen_context.py: a K=4 U-Net widened to K=8 predicts what it did before, and the trainer resumes it."""

import importlib.util
from pathlib import Path

import torch

from tests.fixtures import make_fake_shard
from wm.data.schema import NULL_ACTION
from wm.inference import FRAME_SIZE as H
from wm.models.unet import UNet, UNetConfig
from wm.train.trainer import load_run_config, run

REPO = Path(__file__).resolve().parents[1]
C, B = 3, 2


def _script():
    spec = importlib.util.spec_from_file_location("widen_context", REPO / "scripts/widen_context.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unet(K: int) -> UNet:
    return UNet(UNetConfig(C=C, K=K, H=H, ch=[8, 16], n_res=1, emb_dim=32, n_levels=10)).eval()


def test_widened_net_ignores_the_extra_older_frames():
    torch.manual_seed(0)
    old = _unet(4)
    with torch.no_grad():  # every weight non-zero, including the zero-initialised output conv
        for p in old.parameters():
            p.normal_(0, 0.2)
    new = _unet(8)
    new.load_state_dict(_script().widen_state(old.state_dict(), C, 4, 8))
    x, c_noise = torch.randn(B, C, H, H), torch.randn(B)
    context = torch.randn(B, 8 * C, H, H)  # oldest first; the first 4 frames are new to the widened net
    actions = torch.randint(0, NULL_ACTION + 1, (B, 8))
    levels = torch.randint(0, 10, (B, 8))
    with torch.no_grad():
        ref = old(x, c_noise, context[:, 4 * C:], actions[:, 4:], levels[:, 4:])
        out = new(x, c_noise, context, actions, levels)
        other = new(x, c_noise, torch.cat([torch.randn(B, 4 * C, H, H), context[:, 4 * C:]], 1),
                    torch.cat([torch.randint(0, NULL_ACTION + 1, (B, 4)), actions[:, 4:]], 1), levels)
    assert ref.abs().mean() > 0.1
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(other, ref, atol=1e-5, rtol=1e-5)


def test_trainer_resumes_the_widened_run_from_step_zero(tmp_path: Path):
    make_fake_shard(tmp_path / "data/fake", 3, [14, 16, 13], H, H)
    sets = {"data.root": tmp_path / "data", "data.dirs": "[fake]", "data.batch_size": 2, "data.num_workers": 0,
            "data.val_fraction": 0.3, "model.ch": "[8,16]", "model.n_res": 1, "model.emb_dim": 32,
            "train.steps": 2, "train.runs_dir": tmp_path / "runs", "train.warmup_steps": 1, "train.val_windows": 2,
            "train.n_samples": 1, "train.save_every": 1, "train.aug_max": 0.7}
    overrides = [f"{k}={v}" for k, v in sets.items()]
    assert run(load_run_config(REPO / "configs/train/debug_aug.yaml", overrides + ["data.K=4"])) == 0
    (src,) = (tmp_path / "runs").glob("*_debug_aug/checkpoints/ckpt_last.pt")
    ft = REPO / "configs/train/ft_k8_pilot.yaml"
    assert _script().main(["--config", str(ft), "--from", str(src)] + [a for o in overrides for a in ("--set", o)]) == 0
    (dst,) = (tmp_path / "runs").glob("*_ft_k8_pilot/checkpoints/ckpt_last.pt")
    init = torch.load(dst, map_location="cpu", weights_only=False)
    old = torch.load(src, map_location="cpu", weights_only=False)
    assert init["step"] == 0 and init["config"]["data"]["K"] == 8
    assert init["ema"]["conv_in.weight"].shape[1] == 9 * C
    torch.testing.assert_close(init["ema"]["conv_in.weight"][:, 5 * C:], old["ema"]["conv_in.weight"][:, C:])
    assert not init["ema"]["conv_in.weight"][:, C:5 * C].any()

    assert run(load_run_config(ft, overrides), resume="auto") == 0
    done = torch.load(dst, map_location="cpu", weights_only=False)
    assert done["step"] == 2 and done["config"]["data"]["K"] == 8
