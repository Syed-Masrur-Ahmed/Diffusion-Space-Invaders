#!/bin/bash
# Submit the final-evaluation GPU jobs on Discovery (what Milestone 2 did not cover). Run from the repo root.
#
#   DATA_ROOT=<scratch>/data DRY_RUN=1 bash scripts/slurm/final_runs.sh   # print, submit nothing
#   DATA_ROOT=<scratch>/data bash scripts/slurm/final_runs.sh             # submit
#   python scripts/final_report.py write --config configs/eval/final.yaml # afterwards, login node: tables + figures
#
# Jobs (one L40S each, all on data/eval = validation; data/test was used once, in Milestone 2):
# - rollouts (configs/eval/rollouts.yaml: 64 trajectories, T=200, start 32) of the final model at Euler N=2 (D11)
#   and N=10, and of the debug_aug model at N=2 (it stores num_steps 3, so N is always passed);
# - the speed table: bench_sampling.py on the final model, Euler N in {1,2,3,5,10}, cuda and cpu, quality on
#   512 data/full val windows;
# - the failure gallery: final_gallery.py (configs/eval/final.yaml), written to docs/figures/final_gallery*.
# Outputs go to results/cp6/ and docs/figures/; commit them, then run final_report.py write.
#
# Settings: DATA_ROOT (required), PARTITION (gpuq), GRES (gpu:nvidia_l40s:1), DRY_RUN=1, FINAL_CKPT and
# CP4_AUG_CKPT (defaults below).
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT=<scratch>/data (holds eval/ and full/)}"
PARTITION=${PARTITION:-gpuq}
GRES=${GRES:-gpu:nvidia_l40s:1}
DRY_RUN=${DRY_RUN:-0}
FINAL_CKPT=${FINAL_CKPT:-runs/20261118-0501_final/checkpoints/ckpt_last.pt}
CP4_AUG_CKPT=${CP4_AUG_CKPT:-runs/20261117-0431_debug_aug/checkpoints/ckpt_last.pt}
OUT=results/cp6

gpu_eval() {  # gpu_eval <command> [time]: one eval.sbatch job (eval.sbatch execs CMD)
  if [ "$DRY_RUN" = 1 ]; then
    echo "CMD=\"$1\" sbatch --partition=$PARTITION --gres=$GRES --time=${2:-01:00:00} scripts/slurm/eval.sbatch"
  else
    CMD=$1 sbatch --parsable --partition="$PARTITION" --gres="$GRES" --time="${2:-01:00:00}" scripts/slurm/eval.sbatch
  fi
}

rollouts() {  # rollouts <name> <ckpt> <steps> [time]
  [ -f "$OUT/rollouts/$1/metrics.json" ] && { echo "skip $1: done" >&2; return; }
  gpu_eval "python scripts/eval_rollouts.py --config configs/eval/rollouts.yaml --models $2 \
--set 'dataset_dirs=[$DATA_ROOT/eval]' --set num_steps=$3 --set n_videos=0 --set out_dir=$OUT/rollouts/$1" "${4:-01:00:00}"
}

[ "$DRY_RUN" = 1 ] || mkdir -p runs
rollouts final_n2 "$FINAL_CKPT" 2
rollouts final_n10 "$FINAL_CKPT" 10 02:00:00
rollouts cp4_aug "$CP4_AUG_CKPT" 2
[ -f "$OUT/bench/results.json" ] || gpu_eval "python scripts/bench_sampling.py --config configs/eval/bench_sampling.yaml \
--set model=$FINAL_CKPT --set 'methods=[euler]' --set 'devices=[cuda,cpu]' \
--set 'data.dataset_dirs=[$DATA_ROOT/full]' --set data.num_workers=4 --set out_dir=$OUT/bench" 02:00:00
[ -f docs/figures/final_gallery.json ] || gpu_eval "python scripts/final_gallery.py --config configs/eval/final.yaml \
--set gallery.model=$FINAL_CKPT --set 'gallery.dataset_dirs=[$DATA_ROOT/eval]'"
