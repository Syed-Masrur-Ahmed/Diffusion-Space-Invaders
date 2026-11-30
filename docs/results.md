# Results: a diffusion world model of Space Invaders

Every number and figure for the write-up. Each table sits between `table` markers and is written by

```bash
python scripts/final_report.py write --config configs/eval/final.yaml   # tables below + docs/figures/final_horizon_*.png
python scripts/final_report.py check --config configs/eval/final.yaml   # fails if a table is out of date (also a test)
```

from result files in git. `configs/eval/final.yaml` (section `report`) names the source file of every row, and
each section below gives the command that rewrites that file. GPU commands run on Discovery from the repo root,
with `DATA_ROOT=<scratch>/data`. Rows marked "not run yet" come from `scripts/slurm/final_runs.sh` (section 8).

## 1. Setup

- **Game:** `ALE/SpaceInvaders-v5`, 6 actions, frame skip 4 with a max over the last 2 frames, 84×84 RGB (D1, D2, D10).
- **Model:** pixel-space EDM diffusion U-Net that predicts the next frame from K = 4 past frames and the 4
  actions that link them (adaptive group norm). Context noise augmentation in training (D22).
- **Final model** (`runs/20261118-0501_final`, Discovery): `base` U-Net, 34.4M parameters, batch 128, 200k steps
  on `data/full` (5M steps of agent and random play, 6,355 episodes). Sampling: EMA weights, Euler with 2 steps,
  no action guidance (`w` = 1), context level 0 (D11, D22, D23). Trained with `scripts/slurm/final_chain.sh`.
- **Comparison models** (Milestone 2, `scripts/slurm/m2_runs.sh train`): `small` U-Net (14.3M), batch 64, 50k steps
  on `data/full`. **R0** has no context noise (three seeds); **X1** is R0 with context noise. **M1** is the
  Milestone 1 `small` model (20k steps on `data/debug`). **copy-last** repeats the last context frame.
- **Splits:** `data/eval` (100 episodes, seeds ≥ 1e9) is validation. `data/test` (100 episodes, seeds ≥ 1.5e9)
  was evaluated once, in Milestone 2. Neither shares a seed with the training data.
- **Protocol (ROADMAP 4.11):** single-step metrics on 2,048 evenly spaced windows whose target is at step ≥ 60
  (earlier windows can be byte-identical to training windows). Rollouts: 64 trajectories (one per episode),
  start at row 32, 200 generated frames from 4 real ones and the recorded actions. Mean ± 95% CI throughout.
- **Caveat:** the emulator has hidden state (RNG, timers) that the frames do not show, such as when aliens fire.
  A perfect model would still drift from the recorded game, so pixel metrics fall with the horizon for every
  model. Beyond h ≈ 50 rank models on LPIPS and the game-event metrics, not PSNR.

## 2. Single-step prediction (teacher-forced)

Test set (`DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh test` and `... m2_runs.sh m1test`):

<!-- table: single_step_test -->
| Model | Windows | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|---|
| copy-last | 2048 | 34.63 ± 0.72 | 0.9673 ± 0.0016 | 0.0087 ± 0.0005 |
| M1 (small, 20k, data/debug) | 2048 | 34.21 ± 0.21 | 0.7698 ± 0.0020 | 0.0057 ± 0.0005 |
| R0 (small, 50k) | 2048 | 35.50 ± 0.24 | 0.8443 ± 0.0016 | 0.0066 ± 0.0005 |
| R0 seed 1 | 2048 | 36.25 ± 0.25 | 0.8751 ± 0.0015 | 0.0061 ± 0.0005 |
| R0 seed 2 | 2048 | 35.46 ± 0.23 | 0.8471 ± 0.0015 | 0.0062 ± 0.0005 |
| X1 (R0 + context noise) | 2048 | 36.77 ± 0.27 | 0.9065 ± 0.0014 | 0.0064 ± 0.0005 |
| Final (base, 200k) | 2048 | 40.29 ± 0.40 | 0.9436 ± 0.0016 | 0.0061 ± 0.0005 |
<!-- /table -->

Validation, `data/full` val split (`... m2_runs.sh eval`):

<!-- table: single_step_val -->
| Model | Windows | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|---|
| copy-last | 2048 | 34.14 ± 0.69 | 0.9657 ± 0.0016 | 0.0116 ± 0.0006 |
| M1 (small, 20k, data/debug) | 2048 | 34.11 ± 0.20 | 0.7344 ± 0.0026 | 0.0085 ± 0.0006 |
| Final (base, 200k) | 2048 | 40.62 ± 0.37 | 0.9371 ± 0.0015 | 0.0065 ± 0.0006 |
<!-- /table -->

The final model is about 5.7 dB above copy-last on the test set. Copy-last has the best SSIM because most of
the frame is static between steps. The 2-step sampler fixes the background speckle that kept the CP3 model's
SSIM low (D11). Prediction grids: `results/milestone2/test/single_step/*/grid.png`.

## 3. Autoregressive rollouts

Test set (`... m2_runs.sh test`, `... m2_runs.sh m1test`). Figure: `docs/figures/final_horizon_test.png`.

PSNR (dB):

<!-- table: rollouts_test.psnr -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 30.32 ± 0.92 | 20.52 ± 0.15 | 15.73 ± 0.27 | 15.85 ± 0.15 | 16.02 ± 0.32 |
| M1 (small, 20k, data/debug) | 34.73 ± 1.21 | 24.16 ± 0.91 | 16.89 ± 0.46 | 15.89 ± 0.15 | 16.52 ± 0.33 |
| R0 (small, 50k) | 36.18 ± 1.22 | 24.14 ± 0.50 | 16.56 ± 0.35 | 15.84 ± 0.09 | 16.34 ± 0.31 |
| R0 seed 1 | 37.42 ± 1.21 | 26.29 ± 1.15 | 17.26 ± 0.44 | 15.77 ± 0.14 | 16.72 ± 0.35 |
| R0 seed 2 | 34.38 ± 1.45 | 26.13 ± 0.82 | 17.83 ± 0.46 | 15.96 ± 0.26 | 16.86 ± 0.34 |
| X1 (R0 + context noise) | 37.03 ± 1.55 | 28.00 ± 1.33 | 22.84 ± 1.05 | 19.67 ± 0.83 | 17.26 ± 0.43 |
| Final (base, 200k) | 45.67 ± 1.09 | 38.14 ± 2.09 | 23.12 ± 1.48 | 18.57 ± 0.75 | 16.82 ± 0.52 |
<!-- /table -->

SSIM:

<!-- table: rollouts_test.ssim -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 0.9685 ± 0.0083 | 0.8357 ± 0.0059 | 0.6264 ± 0.0129 | 0.6195 ± 0.0059 | 0.5912 ± 0.0231 |
| M1 (small, 20k, data/debug) | 0.8021 ± 0.0079 | 0.6488 ± 0.0120 | 0.4416 ± 0.0146 | 0.3915 ± 0.0081 | 0.3950 ± 0.0196 |
| R0 (small, 50k) | 0.8678 ± 0.0055 | 0.8186 ± 0.0086 | 0.5899 ± 0.0134 | 0.5460 ± 0.0055 | 0.5466 ± 0.0207 |
| R0 seed 1 | 0.8984 ± 0.0043 | 0.8504 ± 0.0104 | 0.6283 ± 0.0148 | 0.5506 ± 0.0079 | 0.5689 ± 0.0216 |
| R0 seed 2 | 0.8713 ± 0.0058 | 0.8324 ± 0.0090 | 0.6301 ± 0.0148 | 0.5388 ± 0.0128 | 0.5547 ± 0.0201 |
| X1 (R0 + context noise) | 0.9168 ± 0.0067 | 0.8748 ± 0.0117 | 0.8015 ± 0.0199 | 0.7126 ± 0.0238 | 0.6193 ± 0.0187 |
| Final (base, 200k) | 0.9665 ± 0.0014 | 0.9502 ± 0.0072 | 0.8301 ± 0.0195 | 0.7115 ± 0.0250 | 0.6226 ± 0.0238 |
<!-- /table -->

LPIPS (lower is better):

<!-- table: rollouts_test.lpips -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 0.0076 ± 0.0018 | 0.0353 ± 0.0013 | 0.0827 ± 0.0037 | 0.1527 ± 0.0118 | 0.2302 ± 0.0116 |
| M1 (small, 20k, data/debug) | 0.0043 ± 0.0020 | 0.0223 ± 0.0027 | 0.0753 ± 0.0043 | 0.1297 ± 0.0101 | 0.2009 ± 0.0111 |
| R0 (small, 50k) | 0.0054 ± 0.0021 | 0.0268 ± 0.0018 | 0.0847 ± 0.0043 | 0.1419 ± 0.0105 | 0.2118 ± 0.0106 |
| R0 seed 1 | 0.0040 ± 0.0017 | 0.0177 ± 0.0024 | 0.0704 ± 0.0039 | 0.1170 ± 0.0080 | 0.1819 ± 0.0104 |
| R0 seed 2 | 0.0068 ± 0.0020 | 0.0167 ± 0.0017 | 0.0681 ± 0.0043 | 0.1024 ± 0.0081 | 0.1682 ± 0.0116 |
| X1 (R0 + context noise) | 0.0049 ± 0.0019 | 0.0154 ± 0.0029 | 0.0321 ± 0.0041 | 0.0652 ± 0.0067 | 0.0954 ± 0.0071 |
| Final (base, 200k) | 0.0009 ± 0.0007 | 0.0053 ± 0.0021 | 0.0335 ± 0.0048 | 0.0716 ± 0.0073 | 0.1198 ± 0.0131 |
<!-- /table -->

Validation (`data/eval`; R0, X1 and copy-last from `... m2_runs.sh posteval`, the rest from
`scripts/slurm/final_runs.sh`). Figure: `docs/figures/final_horizon_val.png`.

PSNR (dB):

<!-- table: rollouts_val.psnr -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 30.20 ± 0.86 | 20.53 ± 0.15 | 15.53 ± 0.21 | 16.08 ± 0.12 | 15.83 ± 0.28 |
| R0 (small, 50k) | 35.75 ± 1.35 | 24.47 ± 0.65 | 16.36 ± 0.28 | 15.90 ± 0.08 | 16.35 ± 0.32 |
| X1 (R0 + context noise) | 36.41 ± 1.64 | 27.89 ± 1.40 | 23.57 ± 1.07 | 20.86 ± 0.87 | 18.53 ± 0.66 |
| CP4 aug-on (small, 50k, data/debug) | 36.23 ± 1.72 | 27.31 ± 1.44 | 22.68 ± 1.22 | 19.16 ± 0.83 | 17.67 ± 0.56 |
| Final, Euler N=2 | 45.55 ± 1.36 | 36.78 ± 2.05 | 22.63 ± 1.14 | 19.08 ± 0.70 | 16.56 ± 0.43 |
| Final, Euler N=10 | 36.88 ± 0.94 | 31.96 ± 1.39 | 22.02 ± 0.97 | 19.45 ± 0.63 | 17.00 ± 0.44 |
<!-- /table -->

SSIM:

<!-- table: rollouts_val.ssim -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 0.9688 ± 0.0083 | 0.8369 ± 0.0057 | 0.6173 ± 0.0097 | 0.6292 ± 0.0049 | 0.5779 ± 0.0196 |
| R0 (small, 50k) | 0.8668 ± 0.0059 | 0.8204 ± 0.0090 | 0.5817 ± 0.0103 | 0.5520 ± 0.0048 | 0.5468 ± 0.0200 |
| X1 (R0 + context noise) | 0.9151 ± 0.0076 | 0.8728 ± 0.0120 | 0.8178 ± 0.0163 | 0.7525 ± 0.0225 | 0.6655 ± 0.0253 |
| CP4 aug-on (small, 50k, data/debug) | 0.9177 ± 0.0076 | 0.8699 ± 0.0128 | 0.7940 ± 0.0216 | 0.6986 ± 0.0282 | 0.6361 ± 0.0265 |
| Final, Euler N=2 | 0.9651 ± 0.0022 | 0.9472 ± 0.0086 | 0.8304 ± 0.0183 | 0.7345 ± 0.0233 | 0.6113 ± 0.0227 |
| Final, Euler N=10 | 0.7552 ± 0.0040 | 0.7147 ± 0.0091 | 0.6098 ± 0.0158 | 0.5380 ± 0.0189 | 0.4312 ± 0.0205 |
<!-- /table -->

LPIPS:

<!-- table: rollouts_val.lpips -->
| Model | h=1 | h=10 | h=50 | h=100 | h=200 |
|---|---|---|---|---|---|
| copy-last | 0.0073 ± 0.0017 | 0.0340 ± 0.0012 | 0.0838 ± 0.0027 | 0.1558 ± 0.0074 | 0.2313 ± 0.0096 |
| R0 (small, 50k) | 0.0058 ± 0.0020 | 0.0262 ± 0.0018 | 0.0872 ± 0.0036 | 0.1431 ± 0.0073 | 0.2131 ± 0.0087 |
| X1 (R0 + context noise) | 0.0056 ± 0.0019 | 0.0165 ± 0.0028 | 0.0295 ± 0.0039 | 0.0552 ± 0.0063 | 0.0934 ± 0.0088 |
| CP4 aug-on (small, 50k, data/debug) | 0.0060 ± 0.0020 | 0.0175 ± 0.0030 | 0.0350 ± 0.0053 | 0.0680 ± 0.0077 | 0.1172 ± 0.0136 |
| Final, Euler N=2 | 0.0017 ± 0.0013 | 0.0062 ± 0.0023 | 0.0336 ± 0.0042 | 0.0622 ± 0.0060 | 0.1204 ± 0.0124 |
| Final, Euler N=10 | 0.0029 ± 0.0020 | 0.0074 ± 0.0026 | 0.0323 ± 0.0040 | 0.0591 ± 0.0055 | 0.0984 ± 0.0102 |
<!-- /table -->

The final model is clearly best up to h = 10 and level with X1 (the `small` model with context noise) at
h = 50. At h = 200 X1 has the lower LPIPS (0.095 vs 0.120 on test). Seed noise between the three R0 runs is about 1 dB at h = 50, so only gaps larger than that count.
The rows "Final, Euler N=2 / N=10" answer whether 10 sampler steps help the `base` model at long horizons,
as they did the CP4 `small` model (D11).

## 4. Action control (counterfactuals)

From one real state per episode (64 branches), the real emulator and each model play the same constant action
program for 30 steps (`scripts/eval_counterfactual.py`, CP5-A). Test set (`... m2_runs.sh test`, `... m1test`).

<!-- table: counterfactual_test -->
| Model | Ordered branches | Δx LEFT | Δx NOOP | Δx RIGHT | Fire response (no-fire) | IDM move | IDM fire |
|---|---|---|---|---|---|---|---|
| Real emulator | 41/64 branches | -0.597 | -0.206 | +0.340 | 0.672 (0.094) | 0.688 | 0.571 |
| copy-last | 0/41 real-ordered | +0.000 | +0.000 | +0.000 | 0.094 (0.094) | 0.333 | 0.500 |
| M1 (small, 20k, data/debug) | 38/41 real-ordered | -0.378 | +0.011 | +0.463 | 0.630 (0.094) | 0.686 | 0.558 |
| R0 (small, 50k) | 40/41 real-ordered | -0.425 | -0.023 | +0.457 | 0.578 (0.094) | 0.694 | 0.567 |
| X1 (R0 + context noise) | 41/41 real-ordered | -0.381 | -0.001 | +0.463 | 0.620 (0.094) | 0.694 | 0.554 |
| Final (base, 200k) | 41/41 real-ordered | -0.359 | +0.004 | +0.461 | 0.661 (0.094) | 0.690 | 0.567 |
<!-- /table -->

- **Ordered branches:** the final player x is LEFT < NOOP < RIGHT by more than 2 px. Models are scored on the
  branches the real game orders (in the others the player is at a wall or dies).
- **Δx:** player x change per step (px at 84 wide) for that program.
- **Fire response:** the share of FIRE programs that show a laser in the launch zone within 3 steps; the no-fire
  control is in brackets.
- **IDM move / fire:** agreement of an inverse dynamics model (trained on real transitions only,
  `scripts/train_idm.py`) with the action that was given. The real row is the ceiling.

Every trained model follows the actions. The final model orders all 41 branches, and its IDM agreement equals
the real emulator's. Real NOOP drifts left because the player respawns after a life loss, which the models
rarely produce (section 5). Strips: `results/milestone2/test/counterfactual/counterfactual.png`. On validation
the final model orders 34 of 36 branches (ROADMAP 1.5, CP5 row).

## 5. Game events and memorization (validation)

Pixel detectors for hits (the score changes), life losses (the explosion sprite), the alien count and the
player position, checked against RAM on every `data/eval` frame (hits recall 0.81, precision 0.94; deaths 1.0
and 1.0; alien count vs RAM correlation 0.97). A generated event matches a real one within 2 steps
(`scripts/m2_errors.py events`, `... m2_runs.sh e9`).

<!-- table: events_val -->
| Model | Hits matched | False hits / 100 steps | Deaths matched | Alien error h=20 | h=50 | h=200 | Player x error h=50 (px) |
|---|---|---|---|---|---|---|---|
| copy-last | 0/494 (0%) | 0.00 | 0/37 | 1.14 | 1.34 | 5.76 | 8.07 |
| R0 (small, 50k) | 166/494 (34%) | 6.76 | 0/37 | 2.62 | 4.13 | 9.62 | 0.55 |
| X1 (R0 + context noise) | 2/494 (0%) | 0.02 | 0/37 | 1.82 | 1.65 | 3.16 | 0.77 |
| Final (base, 200k) | 221/494 (45%) | 1.66 | 2/37 | 1.51 | 1.70 | 3.22 | 0.90 |
<!-- /table -->

The final model reproduces 45% of real hits but only 2 of 37 life losses: it rarely kills the player.
X1 almost never registers a hit, which is the price of its long-horizon stability. Missed hits and deaths
are shown in `results/milestone2/e9/events_examples.png` (real above generated, at t-1, t, t+2 and t+5).

Memorization (`scripts/m2_errors.py nn`): median pixel RMSE (0-255) from a frame to its nearest frame among the
4.7M `data/full` training frames, for generated frames and for the real frames at the same step.

<!-- table: nn_val -->
| Model | h=1 generated / real | h=20 generated / real | h=50 generated / real |
|---|---|---|---|
| R0 (small, 50k) | 2.86 / 0.00 | 10.17 / 1.46 | 10.91 / 4.49 |
| X1 (R0 + context noise) | 2.70 / 0.00 | 5.14 / 1.46 | 5.69 / 4.49 |
| Final (base, 200k) | 1.09 / 0.00 | 4.24 / 1.46 | 5.34 / 4.49 |
<!-- /table -->

Generated frames are no closer to the training set than real held-out frames are, so the model is not copying
training frames. Real frames at h = 1 are often exact matches because early-game screens repeat across games.
Examples: `results/milestone2/e9/nn_examples.png`.

## 6. Failure cases (validation)

`python scripts/final_gallery.py --config configs/eval/final.yaml` (job in `final_runs.sh`) rolls the final model
out on the section 3 trajectories and scores every generated frame with the section 5 detectors:

<!-- table: gallery -->
| Model | Horizons | LPIPS | Alien error (signed) | Vanished ≥ 1 | Hallucinated ≥ 1 | Real laser frames | Laser missed | Phantom laser |
|---|---|---|---|---|---|---|---|---|
| Final (base, 200k) | 1-10 | 0.0031 | -0.35 | 11.1% | 1.1% | 139 | 9.4% | 1.20% |
| Final (base, 200k) | 11-50 | 0.0218 | -0.78 | 35.2% | 16.8% | 555 | 22.3% | 6.33% |
| Final (base, 200k) | 51-200 | 0.0739 | -0.29 | 37.1% | 34.4% | 2117 | 70.9% | 11.35% |
<!-- /table -->

- **Vanished / hallucinated:** the generated alien count is at least one alien below / above the real one.
- **Laser missed / phantom:** the real game shows the player's laser in the launch zone and the model does not,
  or the reverse (share of the real-laser frames and of the other frames).

Figures (each pair of rows is real above generated):
- `docs/figures/final_gallery_drift.png`: the 4 trajectories with the highest mean LPIPS, at h = 1, 10, 50, 100, 200.
- `docs/figures/final_gallery_aliens.png`: 4 vanished-alien cases, then 4 hallucinated ones, at h-10, h-5, h-2, h.
- `docs/figures/final_gallery_laser.png`: the earliest missed lasers, then the earliest phantom ones, same frames.

## 7. Speed

Batch-1 frames per second of the final model (`scripts/bench_sampling.py`, job in `final_runs.sh`; quality is
teacher-forced on 512 `data/full` val windows). One agent step is 1/15 s of game time, so 15 frames/s is real time.

<!-- table: speed -->
| Model | Device | Euler N | Frames/s | PSNR (dB) | LPIPS |
|---|---|---|---|---|---|
| Final (base, 200k) | cuda | 1 | 277.5 | 41.04 | 0.0061 |
| Final (base, 200k) | cuda | 2 | 130.1 | 41.05 | 0.0060 |
| Final (base, 200k) | cuda | 3 | 92.4 | 37.41 | 0.0055 |
| Final (base, 200k) | cuda | 5 | 63.7 | 35.96 | 0.0060 |
| Final (base, 200k) | cuda | 10 | 28.8 | 34.93 | 0.0063 |
| Final (base, 200k) | cpu | 1 | 15.4 | 41.18 | 0.0057 |
| Final (base, 200k) | cpu | 2 | 7.8 | 41.20 | 0.0055 |
| Final (base, 200k) | cpu | 3 | 5.6 | 37.76 | 0.0048 |
| Final (base, 200k) | cpu | 5 | 3.4 | 36.31 | 0.0053 |
| Final (base, 200k) | cpu | 10 | 1.7 | 35.22 | 0.0057 |
<!-- /table -->

For reference, the CP4 `small` model ran at 280 / 148 / 101 / 61 / 31 frames/s with Euler 1 / 2 / 3 / 5 / 10
steps on one L40S (ROADMAP 1.5, CP4 sampler benchmark), and the playable demo runs a `small` model at about
25 frames/s on an Apple laptop (MPS; `progress/cp6-B.md`).

## 8. Ablations and pending runs

- Context length, context-noise mode, sampler steps and CFG weight (CP6-C) are in
  `docs/figures/ablation_results.md` and `docs/figures/ablation_*.png` once those jobs have run
  (`scripts/run_ablations.py`, see `progress/cp6-C.md`). Milestone 2 already showed the context-noise effect at
  `data/full` scale (X1 vs R0, section 3).
- `DATA_ROOT=<scratch>/data bash scripts/slurm/final_runs.sh` submits the CP6-A jobs: validation rollouts of
  the final model at N=2 and N=10 and of the CP4 aug-on model, the speed table and the failure gallery. Commit
  `results/cp6/` and `docs/figures/final_gallery*`, then run `final_report.py write`.
