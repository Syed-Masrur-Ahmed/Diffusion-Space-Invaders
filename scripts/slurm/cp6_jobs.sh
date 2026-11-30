#!/bin/bash
# Submit every CP6-A and CP6-C Discovery job from one place. Run from the repo root on main (after the cp6 merges).
#
#   DRY_RUN=1 bash scripts/slurm/cp6_jobs.sh   # print the commands, submit nothing
#   bash scripts/slurm/cp6_jobs.sh             # submit
#
# CP6-A (scripts/slurm/final_runs.sh): final-model rollouts at N=2 and N=10, CP4 aug rollouts, speed table, gallery.
# CP6-C (scripts/run_ablations.py submit): K=1, K=8 and per_frame training runs, then four eval jobs that wait
# for them. Both skip outputs that already exist, so a rerun resubmits only what is missing (but do not rerun
# while a CP6-C training job is still running).
#
# Afterwards, on the login node:
#   python scripts/final_report.py write --config configs/eval/final.yaml
#   python scripts/run_ablations.py report --config configs/eval/ablations.yaml
#
# Settings: DATA_ROOT (default below), DRY_RUN=1; PARTITION, GRES, FINAL_CKPT, CP4_AUG_CKPT pass through to
# final_runs.sh.
set -euo pipefail
export DATA_ROOT=${DATA_ROOT:-/dartfs-hpc/scratch/f0079km/wm/data}
export DRY_RUN=${DRY_RUN:-0}

echo "== CP6-A" >&2
bash scripts/slurm/final_runs.sh

echo "== CP6-C" >&2
dry=()
[ "$DRY_RUN" = 1 ] && dry=(--dry-run)
python scripts/run_ablations.py submit --config configs/eval/ablations.yaml --set "data_root=$DATA_ROOT" ${dry[@]+"${dry[@]}"}
