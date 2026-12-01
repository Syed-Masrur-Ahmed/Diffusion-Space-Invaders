# cp6-C: Ablations

## Summary
- `scripts/run_ablations.py` runs the four CP6-C ablations, each next to copy-last. It has three subcommands:
  - `submit` sends one `train.sbatch` job for each unfinished training run. It then sends one `eval.sbatch` job per ablation, which waits (`afterok`) for the runs that ablation needs.
  - `eval --only <ablation>` is what each eval job runs. For every variant it runs rollouts (n=64, T=100), action sensitivity (LEFT vs RIGHT) and the CP5-A counterfactuals, in-process. Evals whose output already exists are skipped.
  - `report` writes `docs/figures/ablation_results.md` (two tables per ablation) and `docs/figures/ablation_<ablation>.png` (horizon curves).
- The ablations:
  - **context_length:** K = 1, 4, 8. Two new runs, `configs/train/ablate_k{1,8}.yaml`. K=4 is the CP4-B aug-on run.
  - **context_noise:** off and `shared` are the two CP4-B runs. `per_frame` is a new run, `configs/train/ablate_per_frame.yaml`.
  - **steps:** Euler N ∈ {1, 2, 3, 5, 10} on the final model, inference only.
  - **cfg:** w ∈ {1, 1.5, 2, 3} on the final model, inference only. Controllability is reported per `w`, as asked, not chosen by `propose_cfg_weight`.
- Each new run is `debug_aug.yaml` (small U-Net, `data/debug`, 50k steps, seed 0, `aug_max` 0.7 `shared`) with only `name` and the ablated key changed. A test checks this.
- **No results yet.** This machine has no data and no GPU, so everything is handed to Syed below. Milestone 2 already covers context noise at `data/full` scale (X1: +6.7 dB rollout PSNR at h50), so that is not repeated.

## Files
Created:
- `scripts/run_ablations.py`
- `configs/train/ablate_k1.yaml`, `configs/train/ablate_k8.yaml`, `configs/train/ablate_per_frame.yaml`
- `configs/eval/ablations.yaml` (not in Owns, see Deviations)
- `tests/test_ablations.py` (not in Owns, see Deviations)
- `progress/cp6-C.md`

Modified: none. `docs/figures/ablation_*` are written by `report` once the jobs have run.

## Tests
Added in `tests/test_ablations.py` (19):
- **Configs:**
  - each `ablate_*.yaml` differs from `debug_aug.yaml` only in `name` and its one key, and keeps the debug scale (`small` channels, `data/debug`, 50k steps, seed 0, `aug_max` 0.7, N=2);
  - the script trains exactly these three configs;
  - each one passes a trainer dry run on a fake shard with its own K and noise mode.
- **Alignment** (`encode_rows=True` shards, K ∈ {1, 8}): rollout frame j decodes to row j and is generated with actions `a_{j-K}..a_{j-1}`.
- **Plan:**
  - `ablations.yaml` holds the roadmap sweeps, n=64, T=100, D11 (N=2, w=1), the final checkpoint path and `nvidia_l40s`;
  - the variants of each ablation are the expected ones, with unique output dirs;
  - every eval call passes `num_steps` and `cfg_scale` explicitly (the CP4 checkpoints store `num_steps: 3`), uses `data/eval` for rollouts and counterfactuals, and uses `data/debug` or `data/full` val windows for sensitivity;
  - copy-last gets rollouts only.
- **Runs:** `finished_ckpt` picks the newest run that wrote `ckpt_0050000.pt` and ignores unfinished runs and other names. `resolve_models` names the unfinished runs.
- **Submit:**
  - finished runs are not retrained, and the eval jobs depend on exactly the training jobs they need;
  - the eval `CMD` carries the same `--set` overrides;
  - `--only steps cfg` submits no training;
  - `--dry-run` prints the commands and runs nothing.
- **End to end on fake shards with tiny checkpoints:**
  - `eval` writes every rollout and sensitivity output, and a second run skips them;
  - `report` writes the tables, with the numbers taken from the eval JSON files, and all four plots;
  - a missing eval shows as "not run".
- `env`: the same with the counterfactuals on a tiny real-emulator shard. K=1, 4 and 8 get identical branches.

Commands (macOS arm64, CPU, Python 3.13.16, torch 2.14.1):
- `pytest -m "not slow and not gpu and not network"`: 379 passed, 8 deselected, in 50 s (360 at the `milestone2` tag).
- `pytest -m "slow or network or env or gpu"`: 29 passed, 1 skipped, in 85 s. The skip is `tests/test_unet.py::test_forward_time_batch64` (no CUDA). This workflow adds one `env` test and no `slow`, `gpu` or `network` tests.
- Local environment: the `.venv` was created at the repo's old path (`~/ait budapest/deep learning/...`), so `activate` and the editable install point there. Subprocess tests then fail on `import wm` (21 tests). I ran the suites as `PYTHONPATH=$PWD .venv/bin/python -m pytest ...`. Re-running `setup.sh` fixes it. This is unrelated to this workflow.

## Results
Discovery jobs ran on 2026-11-30 (commit `d1db010`). The full tables are in `docs/figures/ablation_results.md` and the plots in `docs/figures/ablation_{context_length,context_noise,steps,cfg}.png`.

The expected checks pass:
- `cfg` at w = 1.5/2/3 orders 35/35/36 of 36 branches, with fire response 0.583/0.552/0.521, matching CP5-C.
- In `steps`, N=2 equals the w = 1 row.
- Every variant used the same trajectories and branches.

Rollouts below are `data/eval`, T=100, as PSNR dB / LPIPS.

- **Context length: K=8 is much better.**

  | Variant | h=10 | h=50 | h=100 |
  |---|---|---|---|
  | K=1 | 24.65 / 0.023 | 21.41 / 0.039 | 18.54 / 0.070 |
  | K=4 | 29.35 / 0.014 | 22.72 / 0.035 | 19.49 / 0.064 |
  | K=8 | **35.36 / 0.003** | **30.07 / 0.011** | **24.15 / 0.040** |

  Control is the same for K=4 and K=8 (35-36/36 ordered, IDM move 0.675/0.692). K=1 has a weak fire response (0.39 vs 0.54).

  Single-step check (`scripts/slurm/k8_check.sbatch`, `results/cp6/k8_check/`; 2,048 `data/debug` val targets at step ≥ 60, the same targets for every K; N=2), PSNR / SSIM / LPIPS:
  - copy-last: 33.94 / 0.966 / 0.0121
  - K=1: 33.94 / 0.831 / 0.0110
  - K=4: 37.13 / 0.889 / 0.0078
  - K=8: **42.18 / 0.941 / 0.0034**

  Val loss at 47k-50k averages 0.00108 for K=8, against 0.00156 for K=4 and 0.00148 for K=1.

  No sign of a leak:
  - K=8 has 0% of windows at the PSNR cap.
  - The loss drop is ~30%, not a collapse.
  - The grids show K=8 occasionally drawing the wrong alien pose sharply.

  What the grids show: K=4's errors are the alien animation pose (it blends the two march poses), and K=8 mostly gets it right. The march and animation cycle is longer than 4 agent steps, so 4 frames often cannot show its phase. A second seed (`scripts/slurm/k8_seed.sh`, 2026-12-01) reproduces it: K=8 seed 1 scores 42.05 dB single-step and 29.82 dB at h=50, against 38.39 and 22.41 for K=4 seed 1. The seed-to-seed spread (≤ 1.3 dB) is much smaller than the K=8 gain.
- **Context noise:** off collapses at long horizons (h=50: 16.59 / 0.080). `shared` (22.72 / 0.035) and `per_frame` (22.57 / 0.032) are equal within CI; `per_frame` is slightly ahead at h=100 (0.057 vs 0.064 LPIPS), within seed noise. Keep `shared` (D22).
- **Steps** (final model):

  | N | h=1 | h=50 | h=100 | eval s |
  |---|---|---|---|---|
  | 1 | 46.07 | 23.44 | 19.16 | 13 |
  | 2 | 46.08 | 23.72 | 19.09 | 25 |
  | 3 | 40.30 | 23.15 | 20.01 | 37 |
  | 5 | 38.78 | 22.87 | 19.52 | 61 |
  | 10 | 37.52 | 22.55 | 19.49 | 121 |

  LPIPS is 0.030-0.032 at h=50 for every N. Control is equal (34-35/36). N=1 ties N=2 at half the cost, and more steps lose short-horizon quality without a gain to h=100. D11 (N=2) holds on `base`.
- **CFG** (final model, w = 1/1.5/2/3):
  - h=50 PSNR: 23.72/23.83/23.67/22.38
  - ordered: 34/35/35/36 of 36
  - fire response: 0.599/0.583/0.552/0.521
  - IDM move: 0.681/0.679/0.675/0.674

  The LEFT/RIGHT sensitivity rises with w (1.97 → 3.75) by construction. w > 1 adds nothing measurable at 2× cost, so w = 1 holds (D11).


**For Syed (Discovery, from the repo root on this branch or after the merge).** Prerequisites:
- `<scratch>/data` holds `debug/`, `eval/` (the 39,860-row copy) and `full/`.
- `runs/` holds `20261117-0431_debug_aug`, `20261117-0431_debug_noaug`, `20261118-0501_final` and `idm/idm.pt`.
- The LPIPS AlexNet weights are cached (login node, ROADMAP 1.2).

```bash
python scripts/run_ablations.py submit --config configs/eval/ablations.yaml \
  --set data_root=/dartfs-hpc/scratch/f0079km/wm/data --dry-run    # check, then drop --dry-run
```

This submits the following (dry-run output; `<...>` are the job ids of the training jobs):

```bash
CONFIG=configs/train/ablate_k1.yaml sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=06:00:00 scripts/slurm/train.sbatch --set data.root=/dartfs-hpc/scratch/f0079km/wm/data
CONFIG=configs/train/ablate_k8.yaml sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=06:00:00 scripts/slurm/train.sbatch --set data.root=/dartfs-hpc/scratch/f0079km/wm/data
CONFIG=configs/train/ablate_per_frame.yaml sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=06:00:00 scripts/slurm/train.sbatch --set data.root=/dartfs-hpc/scratch/f0079km/wm/data
CMD='python scripts/run_ablations.py eval --config configs/eval/ablations.yaml --set data_root=/dartfs-hpc/scratch/f0079km/wm/data --only context_length' sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=03:00:00 '--dependency=afterok:<ablate_k1>:<ablate_k8>' scripts/slurm/eval.sbatch
CMD='python scripts/run_ablations.py eval --config configs/eval/ablations.yaml --set data_root=/dartfs-hpc/scratch/f0079km/wm/data --only context_noise' sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=03:00:00 '--dependency=afterok:<ablate_per_frame>' scripts/slurm/eval.sbatch
CMD='python scripts/run_ablations.py eval --config configs/eval/ablations.yaml --set data_root=/dartfs-hpc/scratch/f0079km/wm/data --only steps' sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=03:00:00 scripts/slurm/eval.sbatch
CMD='python scripts/run_ablations.py eval --config configs/eval/ablations.yaml --set data_root=/dartfs-hpc/scratch/f0079km/wm/data --only cfg' sbatch --partition=gpuq --gres=gpu:nvidia_l40s:1 --time=03:00:00 scripts/slurm/eval.sbatch
```

- **Compute:** three 50k-step `small` runs at ~2.4 h each on one L40S (K=8 reads 9 frames per window instead of 5, so allow a bit more). Then four eval jobs. Each runs every eval of its ablation and should take well under the 3 h limit.
- **Re-running:** a failed or timed-out eval job can be resubmitted with the same `CMD` without a dependency; finished evals are skipped. Don't resubmit `submit` while a training job is still running, because a second `--resume auto` job would train the same run.
- **Afterwards**, on the login node: `python scripts/run_ablations.py report --config configs/eval/ablations.yaml`. Commit `docs/figures/ablation_*` and paste the tables here. The eval outputs stay in `runs/ablations/` (not in git).
- **Expected checks:**
  - in `cfg`, the `w` = 1.5/2/3 counterfactual rows should match CP5-C (ordered 35/35/36 of 36, fire 0.583/0.552/0.521);
  - in `steps`, N=2 is the `w` = 1 row;
  - the report says whether every variant used the same trajectories and branches.

## Deviations
- **Branched from tag `milestone2`, not `cp5`.** `milestone2` is `cp5` plus the Milestone 2 merge. The 1.2 text the team pointed to, `min_step` and the X1/X2 results only exist there, and `cp6/B-demo` branched from it too.
- **Files outside Owns:**
  - `configs/eval/ablations.yaml` (section 3.4 lets a workflow add configs, and 4.12 wants hyperparameters and cluster settings out of the script);
  - `tests/test_ablations.py` (CLAUDE.md requires tests; the roadmap lists none for CP6-C).
- **The table goes to `docs/figures/ablation_results.md`, not `docs/results.md`.** `docs/results.md` is owned by CP6-A, so CP6-A should include or link this file.
- **Counterfactuals for every ablation**, not only horizon and sensitivity. Per the team's note and CP5-C's follow-up, the LEFT/RIGHT score rises with `w` by construction and is not a measure of control.
- **The CFG ablation reruns CP5-C rather than reusing its numbers.** That way every row comes from the same code, branches and job. It also adds rollouts per `w`, which CP5-C did not have.
- **Reference runs are reused, not retrained.** K=4/`shared` and off are the CP4-B checkpoints, as the roadmap says, and they store `num_steps: 3`. Every eval passes `num_steps` explicitly, so all variants sample at N=2 except in the steps sweep. Seed noise is ~1.07 dB rollout PSNR at h50 (Milestone 2), so a smaller gap between `per_frame` and `shared` is not a difference.
- **One model per eval call.** Different K, N and `w` need separate `eval_rollouts.py` and `eval_counterfactual.py` calls. Rollout trajectories are episodes with at least `start + K + T` rows, so K=8 could in principle pick different episodes than K=1; the report checks this. Counterfactual branches are identical for K ≤ `min_step` (32), as the `env` test shows.
- **Settings left open by the roadmap:**
  - Rollouts and counterfactuals use `data/eval` (validation), not `data/test`, which Milestone 2 used once.
  - The table horizons are 1, 10, 50 and 100.
  - The steps sweep is Euler only: Heun at N=2 is still broken (CP4).
  - The detector calibration is off in the counterfactual runs, because it does not depend on the model and CP5-A already reported it.

## Interface change requests
None.

## Follow-ups
- **Syed:** submit the jobs above, then run `report`, commit `docs/figures/ablation_*` and fill in Results.
- **CP6-A:** include `docs/figures/ablation_results.md` in `docs/results.md`.
- **Integrator:** the D11 step count was never rechecked on the `base` model. The `steps` table answers that, with LPIPS beyond h=50 as the deciding metric (CP4).
- **Local setup:** re-run `setup.sh` on this machine. The `.venv` points at the old repo path.
