#!/bin/bash
# Second seed for the CP6-C context-length result (K=8 vs K=4, small U-Net, data/debug, 50k steps). Run from the
# repo root on Discovery:
#
#   DRY_RUN=1 bash scripts/slurm/k8_seed.sh     # print the sbatch commands, submit nothing
#   bash scripts/slurm/k8_seed.sh               # submit: 2 training jobs + 1 eval job that waits for both
#   bash scripts/slurm/k8_seed.sh eval          # what the eval job runs (also rerunnable by hand on a GPU node)
#
# Training: ablate_k8.yaml and debug_aug.yaml (the K=4 reference) with seed=1, as ablate_k8_seed1 and
# debug_aug_seed1. Eval, for K=4 and K=8 at seeds 0 and 1, with the CP6-C settings (Euler N=2, w=1, sampler seed 0):
# - rollouts: 64 data/eval trajectories, start 32, T=100, one model per call as run_ablations.py does;
# - single-step: 2,048 data/debug val targets at step >= 60 (the same targets for every K), as k8_check.sbatch.
# Outputs go to runs/k8_seed/; the eval job's log ends with a summary table.
#
# Settings: DATA_ROOT, PARTITION (gpuq), GRES (gpu:nvidia_l40s:1), DRY_RUN=1.
set -euo pipefail
DATA_ROOT=${DATA_ROOT:-/dartfs-hpc/scratch/f0079km/wm/data}
PARTITION=${PARTITION:-gpuq}
GRES=${GRES:-gpu:nvidia_l40s:1}
DRY_RUN=${DRY_RUN:-0}
OUT=runs/k8_seed
STEP_FILE=ckpt_0050000.pt

latest_run() {  # latest_run <name>: newest runs/<stamp>_<name> that finished 50k steps
  ls -d runs/*_"$1" 2>/dev/null | sort | while read -r d; do [ -f "$d/checkpoints/$STEP_FILE" ] && echo "$d"; done | tail -1
}

evaluate() {
  local name run ckpt
  for name in debug_aug ablate_k8 debug_aug_seed1 ablate_k8_seed1; do
    if [ "$name" = debug_aug ]; then run=runs/20261117-0431_debug_aug; else run=$(latest_run "$name"); fi
    ckpt=$run/checkpoints/$STEP_FILE
    [ -f "$ckpt" ] || { echo "missing $name ($ckpt)" >&2; exit 1; }
    [ -f "$OUT/rollouts/$name/metrics.json" ] || python scripts/eval_rollouts.py --config configs/eval/rollouts.yaml \
      --models "$ckpt" --set "dataset_dirs=[$DATA_ROOT/eval]" --set T=100 --set n=64 --set n_videos=0 \
      --set num_steps=2 --set cfg_scale=1 --set "out_dir=$OUT/rollouts/$name"
    [ -n "$(ls "$OUT"/single_step/*"$name"_ckpt_*/metrics.json 2>/dev/null)" ] || \
      python scripts/eval_single_step.py --config configs/eval/single_step.yaml --model "$ckpt" --n 2048 \
      --set "data.dataset_dirs=[$DATA_ROOT/debug]" --set min_step=60 --set num_steps=2 --set cfg_scale=1 \
      --set data.num_workers=4 --set "out_dir=$OUT/single_step"
  done
  python - "$OUT" <<'EOF'
import glob, json, sys
out = sys.argv[1]
print(f"\n{'model':18s} {'K':>2s}  {'1-step PSNR':>12s} {'LPIPS':>7s}  {'PSNR h=10':>10s} {'h=50':>12s} {'h=100':>12s}  {'LPIPS h=50':>10s} {'h=100':>7s}")
for name in ["debug_aug", "debug_aug_seed1", "ablate_k8", "ablate_k8_seed1"]:
    r = json.load(open(f"{out}/rollouts/{name}/metrics.json"))
    m = next(iter(r["models"].values()))
    p, l = m["report"]["psnr"], m["report"]["lpips"]
    s = json.load(open(glob.glob(f"{out}/single_step/*{name}_ckpt_*/metrics.json")[0]))["metrics"]
    f = lambda d, h: f"{d[h]['mean']:.2f} ± {d[h]['ci95']:.2f}"
    print(f"{name:18s} {m['K']:>2d}  {s['psnr']['mean']:>12.2f} {s['lpips']['mean']:>7.4f}  {p['10']['mean']:>10.2f} "
          f"{f(p, '50'):>12s} {f(p, '100'):>12s}  {l['50']['mean']:>10.4f} {l['100']['mean']:>7.4f}")
EOF
}

submit() {  # submit <env assignment> <sbatch args...>: print in a dry run, else submit and echo the job id
  if [ "$DRY_RUN" = 1 ]; then echo "$1 sbatch ${*:2}" >&2; echo DRY; else env "$1" sbatch --parsable "${@:2}"; fi
}

if [ "${1:-}" = eval ]; then evaluate; exit; fi

[ "$DRY_RUN" = 1 ] || mkdir -p runs
jobs=()
for spec in ablate_k8:ablate_k8_seed1 debug_aug:debug_aug_seed1; do
  config=${spec%%:*} name=${spec#*:}
  if [ -n "$(latest_run "$name")" ]; then echo "skip $name: finished" >&2; continue; fi
  jobs+=("$(submit "CONFIG=configs/train/$config.yaml" --partition="$PARTITION" --gres="$GRES" --time=06:00:00 \
    scripts/slurm/train.sbatch --set "data.root=$DATA_ROOT" --set seed=1 --set "name=$name")")
done
dep=()
[ ${#jobs[@]} -gt 0 ] && [ "$DRY_RUN" != 1 ] && dep=(--dependency=afterok:$(IFS=:; echo "${jobs[*]}"))
submit "CMD=bash scripts/slurm/k8_seed.sh eval" --partition="$PARTITION" --gres="$GRES" --time=02:00:00 \
  ${dep[@]+"${dep[@]}"} scripts/slurm/eval.sbatch
echo "above: training job ids (${jobs[*]:-none skipped}), then the eval job id; its log is runs/slurm-<eval id>.out" >&2
