# web: Browser demo (off-roadmap, after cp6-B)

## Summary
- `scripts/export_onnx.py` exports a checkpoint as one ONNX graph per frame, `frame(noise, context, actions)`:
  - the Euler steps are unrolled (`--steps`, default 2) around the EDM denoiser (EMA weights);
  - batch 1, `ctx_level` 0, CFG `w` = 1;
  - `--fp16` also writes a float16 copy;
  - `--scenarios` writes `web/scenarios.json` (the cp6-B scenarios, frames as base64).
- `web/index.html` is the playable demo: the final model, 1 step, fp16, on WebGPU with a WASM CPU fallback, at a target of 15 Hz, with keyboard and touch controls. Each game starts from the real opening frames of a held-out episode (a `fresh_game` scenario, picked at random). It had buttons for all four scenario types until 2026-12-02: those were removed because switching mid-frame mixed two games (see the K=8 follow-up).
- `web/dev.html` is the benchmark page. `web/serve.py` serves `web/` locally with the cross-origin isolation headers that multi-threaded WASM needs.
- `.github/workflows/pages.yml` publishes `web/index.html` to GitHub Pages on each push to `main` that changes it. The model and scenarios are not in git: the page loads them from the Hugging Face repo `Syed-Masrur-Ahmed/diffusion-space-invaders-demo` (`final_1step_fp16.onnx` and `scenarios.json` at its top level), and the browser caches them in Cache Storage.

## Files
- Created:
  - `scripts/export_onnx.py`
  - `web/index.html`, `web/dev.html`, `web/serve.py`
  - `.github/workflows/pages.yml`
  - `tests/test_export_onnx.py`
  - `progress/web.md`
- Modified:
  - `.gitignore`: `*.onnx` and `/web/scenarios.json`
  - `requirements.txt`: appended `onnx`, `onnxscript`, `onnxconverter-common`, `onnxruntime`. `export_onnx.py` needs all four: the ONNX graph, the dynamo exporter, the fp16 conversion and the CPU check.

## Tests
`tests/test_export_onnx.py` adds 3 tests on a tiny checkpoint built from `TinyDenoiserNet`. They skip when the ONNX packages are missing.
- **Torch check:** the `Frame` module at 1 and 2 steps matches `WorldModel.predict_next` for the same seed (atol 1e-5).
- **ONNX check:** the exported graph run in onnxruntime matches `predict_next`:
  - fp32 within 1e-4;
  - fp16 within 2 uint8 levels.
- **Commands** (macOS arm64, CPU, Python 3.13):
  - `pytest tests/test_export_onnx.py`: 3 passed in 4 s.
  - `pytest -m "not slow and not gpu and not network"`: 403 passed, 1 failed.
- **The failure** is `test_ablations.py::test_submit_trains_then_evaluates_with_dependencies`.
  - It comes from cp6-C and only fails when the repo path contains spaces: `shlex.join` correctly quotes `--config '/.../Diffusion Space Invaders/...'`, but the test expects the bare path.
  - It passes from a path without spaces.
  - It is unrelated to this branch.

## Results
All measured in Chrome on an Apple M1 laptop.

| Page / model | Backend | Steps | Precision | Frames/s |
|---|---|---|---|---|
| Spike, M1 model, one call per denoiser step | WebGPU | 2 | fp32 | 13.7 |
| Spike, M1 model, one call per denoiser step | WASM, 8 threads | 2 | fp32 | 3.0 |
| M1 model, one-call graph | WebGPU | 2 | fp32 | 14.6 |
| M1 model, one-call graph | WebGPU | 2 | fp16 | 12.6 |
| Final model (`base`) | WebGPU | 2 | — | 5.8 |
| Final model (`base`) | WebGPU | 1 | fp32 | 11.3 |
| Final model (`base`) | WebGPU | 1 | fp16 | 11.6 |

- Model sizes:
  - M1 model: 30 MB in fp16 (58.5 MB in fp32).
  - Final model, 1 step, fp16: 69 MB.
- fp16 accuracy on the M1 model: at most 0.95 uint8 levels away from `predict_next`.

## Deviations
- This work is not in the roadmap. It extends cp6-B, whose demo needs a local Python install and the checkpoint, so people can play in a browser instead.
- **1 Euler step, not D11's N=2.** 2 steps of the `base` model run at 5.8 frames/s in the browser, which is too slow to play. In CP4's benchmark, 1 step matched 2 steps on single-step PSNR and LPIPS (36.0/36.0 dB), and their rollout PSNR was the same at h=20 and h=50.
- The final model reaches about 11.6 frames/s on an M1 laptop, below the 15 Hz target, so on slower GPUs the game runs slower than the real one.
- Branch `web/feasibility` was rebased onto `main` after the cp6 merge. Before that it was based on `cp6/B-demo`.

## Interface change requests
None.

## Follow-ups
- **Re-exporting the assets:** when the model or scenarios change, re-run `export_onnx.py --steps 1 --fp16 --scenarios demo/scenarios.json` and upload `final_1step_fp16.onnx` and `scenarios.json` to the Hugging Face repo. Use a new folder for a new model, so browsers do not reuse a cached old model with new scenarios.
- **K=8 (D24, 2026-12-02):** the page now loads from the `k8/` folder of the Hugging Face repo, and its text says eight frames. `export_onnx.py` takes K from the checkpoint (a K=8 test was added), and the scenario rows are the same for K=8. The K=4 files stay at the top level of the repo.
- **Normal game only (2026-12-02):** the scenario buttons and the 1-9 keys are gone. A restart pressed while a frame was being generated used to let that frame land in the new game's context. "New game" (and `R`) now waits for the frame in progress. Tested in Chrome on the M1: 25 restarts at random moments while playing, restarts while paused and at the moment of pausing, all leaving exactly the start frames in the context; 11.6-12.2 frames/s with the K=8 model.
- **Browsers without WebGPU** fall back to the WASM CPU backend, which runs about 3 frames/s even on the smaller M1 model. Safari and Firefox support is untested.
  - On GitHub Pages it is slower still. Pages cannot send the COOP/COEP headers, so the page is not cross-origin isolated and the WASM fallback runs on 1 thread (`ort.env.wasm.numThreads`), not 8.
- **Integrator:** add a status-board row and a results-log row to the ROADMAP for this work.
