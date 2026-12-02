# Design

How the model is built and why. Results are in [results.md](results.md).

The approach follows GameNGen (Valevski et al., 2024), scaled down and kept in pixel space like DIAMOND
(Alonso et al., 2024): a diffusion U-Net predicts the next 84×84 frame from the last K frames and the
player's actions.

## Pipeline

```
wm/env.py            game env: 4-frame skip, max-pooled 84×84 frames
scripts/collect.py   agent and random play → HDF5 shards in data/<name>/
wm/data/dataset.py   K-frame training windows, split by episode
scripts/train.py     EDM training of the U-Net
scripts/eval_*.py    single-step, rollout and controllability evaluation
scripts/play_model.py, web/index.html   playable demos
```

## Environment

- `ALE/SpaceInvaders-v5`, 6 actions, no sticky actions, created through `wm.env.make_env(seed)`.
- One step repeats the action for 4 emulator frames and takes the max of the last two, which keeps the
  flickering lasers visible. 15 steps are one second of game time.
- The same seed and actions always give the same frames, so any stored episode can be replayed exactly.
- Frames are max-pooled to 84×84 (area resizing loses the laser in a third of frames).

## Data

HDF5 shards with one row per frame: `frames`, `actions`, `rewards`, `lives`, `ram` and episode indices
(`wm/data/schema.py`). **`actions[i]` is taken at frame `i` and produces frame `i+1`.**
`scripts/validate_data.py` checks the format.

| Dataset | Size | Use |
|---|---|---|
| `data/debug` | 500k steps | small models, ablations |
| `data/full` | 5M steps, 6,355 episodes | final model |
| `data/eval` | 100 episodes | validation |
| `data/test` | 100 episodes | test, used once |

Play comes from a pretrained PPO agent (`sb3/ppo-SpaceInvadersNoFrameskip-v4`) with 5-30% random actions,
plus fully random play. Training windows never cross episodes, and train/val is split by episode.

## Model

- **Diffusion:** EDM (Karras et al., 2022) with σ_d = 0.5 and `ln σ ~ N(−0.4, 1.2²)` in training.
- **U-Net:** the noisy frame and K context frames are stacked on the channel axis. Three levels
  (84 → 42 → 21). Noise level, actions and context-noise level are embedded and injected with adaptive
  group norm. `small` is 14.3M parameters, `base` 34.4M.
- **Context noise:** in training, the context frames get Gaussian noise of a random level (up to σ = 0.7),
  and the model is told the level. At inference the level is 0. This keeps long rollouts from drifting.
- **Action dropout:** 10% of samples get a null action, which allows classifier-free guidance. Guidance
  didn't help, so sampling doesn't use it.
- **Sampling:** EMA weights, 2 Euler steps (1 in the browser, which scores the same).

`WorldModel.from_checkpoint(path).predict_next(context, actions)` in `wm/inference.py` is the interface
used by evaluation and the demos.

## Training

`python scripts/train.py --config configs/train/<name>.yaml`. Each run writes `runs/<time>_<name>/` with
the config, TensorBoard logs and checkpoints. `--resume auto` continues a run exactly.

The final model was trained in two stages:
1. `configs/train/final.yaml`: `base` U-Net, K=4, 200k steps on `data/full` (~42 h on one L40S).
2. `scripts/widen_context.py` extends it to K=8 (the new inputs start at zero), then
   `configs/train/final_k8.yaml` fine-tunes it for 40k steps.

## Evaluation

- **Single-step:** predict real frames from real context.
- **Rollouts:** feed the model its own frames and the recorded actions for 200 steps, compare with the real game.
- **Controllability:** hold the same keys in the model and the real emulator from the same state, and
  compare movement and firing.
- **Game events:** hits, deaths and alien counts in rollouts, and a check that frames aren't memorized.

Metrics are PSNR, SSIM and LPIPS with 95% confidence intervals, always next to a copy-last-frame baseline.

## Decisions

Numbers match the references in `docs/results.md` and code comments.

| # | Decision |
|---|---|
| D8 | RAM is stored for statistics and detector calibration, never given to the model. |
| D9 | Ground truth for rollouts comes from deterministic replay of the stored episode. |
| D10 | 84×84 with max-pool resizing, so the laser stays visible. |
| D11 | 2 Euler steps, no guidance. 1-2 steps beat 3+ on rollouts; guidance didn't improve control and cost 2×. |
| D16 | Agent scores over 5 seeds: agent 1041, ε = 0.2 596, ε = 0.3 291, random 139. |
| D17 | `data/full` includes an ε = 0.05 agent so that later waves are covered (488 wave transitions). |
| D21 | Sampler noise comes from a CPU generator, so results match on CPU, MPS and CUDA. |
| D22 | Context noise in all training: +2.5 dB at h = 20-50 and 22% lower LPIPS at h = 200. |
| D24 | Final model is the K=4 model widened to K=8 and fine-tuned. K=8 was the strongest ablation (+7 dB at h = 50). |

## Pitfalls

1. Action alignment (`actions[i]` → frame `i+1`). Test indexing with `make_fake_shard(encode_rows=True)`.
2. Split by episode, never by frame.
3. `cv2.resize` takes `(W, H)`; save RGB images with `imageio`, not `cv2.imwrite`.
4. Cast `uint8` frames to a wider type before arithmetic.
5. Open HDF5 files inside each DataLoader worker.
