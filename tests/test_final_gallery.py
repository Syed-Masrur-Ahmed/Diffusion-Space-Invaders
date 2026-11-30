"""CP6-A failure gallery: example picking, band rates, rollout alignment, and the script end to end."""

import importlib.util
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
import torch

from tests.fixtures import decode_frame, make_fake_shard
from wm.data.reader import ShardReader, list_shards
from wm.eval import metrics

REPO = Path(__file__).resolve().parents[1]
H = W = 84


def _gallery():
    spec = importlib.util.spec_from_file_location("final_gallery", REPO / "scripts/final_gallery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _no_lpips_download(monkeypatch):
    """LPIPS needs AlexNet weights (network); mean absolute error stands in for it."""
    monkeypatch.setitem(metrics.METRICS, "lpips", lambda p, g: (p - g).abs().flatten(1).mean(1))


def _cfg(data: Path, out: Path, **kw) -> dict:
    cfg = {"model": "copy_last", "dataset_dirs": [str(data)], "n": 2, "start": 2, "T": 5, "K": 4, "num_steps": None,
           "cfg_scale": None, "seed": 0, "batch_size": 1, "bands": [[1, 2], [3, 10]], "n_examples": 2,
           "drift_horizons": [1, 5], "offsets": [-2, 0], "scale": 1, "out_dir": str(out)}
    return {**cfg, **kw}


def test_pick_takes_each_trajectorys_best_masked_frame_best_trajectories_first():
    g = _gallery()
    score = np.array([[1.0, 5, 2], [9, 0, 0], [3, 3, 7]])
    mask = np.ones_like(score, bool)
    mask[1] = False  # trajectory 1 has no eligible frame
    mask[2, 2] = False
    assert g.pick(score, mask, 3) == [(0, 1), (2, 0)]
    assert g.pick(score, mask, 1) == [(0, 1)]
    assert g.pick(score, np.zeros_like(mask), 3) == []


def test_band_stats_rates_over_inclusive_horizon_ranges():
    g = _gallery()
    lp = np.array([[0.1, 0.3, 1.0]])
    err = np.array([[-2.0, 1.0, 0.5]])
    real = np.array([[True, True, False]])
    gen = np.array([[False, True, True]])
    s = g.band_stats(lp, err, real, gen, 1, 2)
    assert s["lpips"] == pytest.approx(0.2)
    assert s["alien_signed_error"] == pytest.approx(-0.5) and s["alien_abs_error"] == pytest.approx(1.5)
    assert s["vanished_frac"] == 0.5 and s["hallucinated_frac"] == 0.5
    assert s["laser_real_frames"] == 2 and s["laser_missed"] == 0.5 and s["laser_phantom"] == 0.0
    assert g.band_stats(lp, err, real, gen, 3, 3)["laser_phantom"] == 1.0


def test_generate_aligns_real_targets_and_context_with_the_episode_rows(tmp_path):
    g = _gallery()
    data = tmp_path / "data"
    make_fake_shard(data, 3, [14, 12, 15], H, W)
    reader = ShardReader(list_shards(data)[0])
    starts = reader.episodes["start"]
    reader.close()
    cfg = _cfg(data, tmp_path / "out")
    traj, real, gen, lp = g.generate(cfg, torch.device("cpu"))
    assert real.shape == gen.shape == (2, 5, H, W, 3) and lp.shape == (2, 5)
    for b, (_, e) in enumerate(traj.episodes):
        first = int(starts[e]) + cfg["start"]
        assert [decode_frame(real[b, t])[0] for t in range(5)] == [first + 4 + t for t in range(5)]  # g_K..g_{K+T-1}
        assert {decode_frame(gen[b, t])[0] for t in range(5)} == {first + 3}  # copy-last repeats context frame K-1
    assert (lp[:, 1:] > lp[:, :1]).all()  # copy-last drifts away from the moving real frames


def test_main_writes_json_and_drift_figure(tmp_path):
    g = _gallery()
    data, out = tmp_path / "data", tmp_path / "out"
    make_fake_shard(data, 3, [14, 12, 15], H, W)
    cfg_path = tmp_path / "final.yaml"
    cfg = _cfg(data, out)
    cfg_path.write_text("gallery:\n" + "".join(f"  {k}: {json.dumps(v)}\n" for k, v in cfg.items()))
    g.main(["--config", str(cfg_path), "--set", "gallery.n_examples=1"])
    result = json.loads((out / "final_gallery.json").read_text())
    assert list(result["bands"]) == ["1-2", "3-10"]  # the last band is cut at T
    assert result["bands"]["1-2"]["laser_real_frames"] == 0
    assert len(result["examples"]["drift"]) == 1 and result["examples"]["drift"][0]["h"] == 1
    assert result["examples"]["vanished"] == []  # fake frames have no alien pixels
    image = iio.imread(out / "final_gallery_drift.png")
    assert image.shape == (2 * H + 4, 2 * W + 2, 3)  # real above generated, h = 1 and 5, 2 px gaps
    assert not (out / "final_gallery_aliens.png").exists()
