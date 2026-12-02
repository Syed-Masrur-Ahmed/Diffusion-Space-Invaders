"""Browser-demo export (scripts/export_onnx.py): the one-call frame graph matches WorldModel.predict_next."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.fixtures import TinyDenoiserNet
from tests.test_inference import C, H, K, W, inputs, run_config, write_ckpt, _random_net
from wm.inference import WorldModel

REPO = Path(__file__).resolve().parents[1]
SEED = 1


def _script():
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    spec = importlib.util.spec_from_file_location("export_onnx", REPO / "scripts/export_onnx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(tmp_path: Path) -> WorldModel:
    ckpt = write_ckpt(tmp_path / "ckpt.pt", run_config(), _random_net(0), _random_net(1))
    return WorldModel.from_checkpoint(ckpt, device="cpu", channels_last=False)


def _graph_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The noise predict_next draws with seed SEED, one context (1, K*C, H, W) and K actions."""
    noise = torch.randn(1, C, H, W, generator=torch.Generator().manual_seed(SEED))
    context, actions = inputs(n=1)
    return noise, context.reshape(1, K * C, H, W), actions


def _reference(model: WorldModel, context: torch.Tensor, actions: torch.Tensor, steps: int) -> np.ndarray:
    return model.predict_next(context.view(1, K, C, H, W), actions, num_steps=steps,
                              generator=torch.Generator().manual_seed(SEED)).numpy()


@pytest.mark.parametrize("steps", [1, 2])
def test_frame_module_matches_predict_next(model: WorldModel, steps: int):
    m = _script()
    noise, context, actions = _graph_inputs()
    with torch.inference_mode():
        out = m.Frame(model, num_steps=steps).eval()(noise, context, actions).numpy()
    np.testing.assert_allclose(out, _reference(model, context, actions, steps), atol=1e-5)


def test_onnx_graph_matches_predict_next_in_fp32_and_fp16(model: WorldModel, tmp_path: Path):
    m = _script()
    pytest.importorskip("onnxscript")  # torch.onnx.export(dynamo=True)
    pytest.importorskip("onnxconverter_common")
    import onnxruntime as ort

    noise, context, actions = _graph_inputs()
    path, fp16 = tmp_path / "frame.onnx", tmp_path / "frame_fp16.onnx"
    torch.onnx.export(m.Frame(model, num_steps=2).eval(), (noise, context, actions), path,
                      input_names=["noise", "context", "actions"], output_names=["frame"], opset_version=18,
                      dynamo=True, external_data=False)
    m.to_fp16(path, fp16)
    ref = _reference(model, context, actions, 2)
    feed = {"noise": noise.numpy(), "context": context.numpy(), "actions": actions.numpy()}
    for p, atol in [(path, 1e-4), (fp16, 2 / 127.5)]:  # fp16: within 2 uint8 levels
        out = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, feed)[0]
        assert out.dtype == np.float32 and out.shape == (1, C, H, W)
        np.testing.assert_allclose(out, ref, atol=atol)


def test_main_exports_a_k8_checkpoint(tmp_path: Path):
    """The D24 final model has K=8: the export builds its check inputs from the checkpoint's K."""
    m = _script()
    pytest.importorskip("onnxscript")
    cfg = run_config()
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, K=8))
    torch.manual_seed(0)
    nets = [TinyDenoiserNet(C=C, K=8, hidden=8) for _ in range(2)]
    ckpt = write_ckpt(tmp_path / "ckpt.pt", cfg, *nets)
    out = tmp_path / "models/frame.onnx"
    m.main(["--ckpt", str(ckpt), "--out", str(out), "--steps", "1"])
    import onnx

    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in onnx.load(str(out)).graph.input}
    assert shapes["context"] == [1, 8 * C, H, W] and shapes["actions"] == [1, 8]
