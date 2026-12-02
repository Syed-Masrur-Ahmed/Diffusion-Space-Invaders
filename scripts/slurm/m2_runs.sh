#!/bin/bash
# Submit the Milestone 2 jobs on Discovery (notebooks/radiant_descent_milestone2.ipynb, E4-E9 and the test set). Run from the repo root.
#
#   DATA_ROOT=<scratch>/data DRY_RUN=1 bash scripts/slurm/m2_runs.sh all   # print, submit nothing
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh data            # data/test + data stats (CPU)
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh subsets         # E6 subset dirs (login node, no job)
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh train           # R0, E5 placebo, E6, E7, E8 training runs
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh eval            # E4: copy-last, M1, final on full val, step >= 60
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh posteval        # E5-E8 evals of every finished training run
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh e9              # E9 error analysis (events, memorization)
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh test            # section 5: the one-time data/test evaluation
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh m1test          # section 5: the M1 model on data/test
#   DATA_ROOT=<scratch>/data bash scripts/slurm/m2_runs.sh curves          # learning curves from TensorBoard (login node)
#
# posteval evaluates each run's ckpt_0050000.pt (the step file the trainer writes at train.steps; ckpt_last.pt
# also exists after a time-limit stop) and skips unfinished runs and evals whose metrics.json already exists,
# so run it again as more runs finish. Per run: single-step metrics on the E4 windows, rollouts on data/eval.
# R0 also gets X2 (sampler steps 3 instead of the default 2). One counterfactual job scores copy-last and
# every finished run against the real emulator, with the IDM (E5: placebo vs R0).
#
# Every training run is configs/train/debug.yaml (small U-Net, batch 64, 50k steps, aug_max 0, seed 0)
# on data/full with exactly one change. R0 has no context noise, so X1 (aug_max 0.7) is one change.
# E6 subsets keep the play-style mix: data/full has 16 writers per job (w = job*16 + i), and
# full_pN links the shards of writers with i < n for every job (n = 2, 4, 8: 12.5/25/50%).
# Links keep the shard names, so each episode stays in the same train/val split.
#
# Settings: DATA_ROOT (required), PARTITION (gpuq), GRES (gpu:nvidia_l40s:1), CPU_PARTITION (standard),
# TIME_SMALL (06:00:00), TIME_BASE (12:00:00), DRY_RUN=1, and for `eval` M1_CKPT and FINAL_CKPT (the Milestone 1 and
# final K=4 checkpoints, defaults below), for `posteval` IDM_CKPT and RUNS_DIR (runs).
#
# e9 and test use copy-last, R0 (test: all 3 seeds), X1 (the best one-change run) and the final K=4 model, and
# need those runs finished. e9 runs on data/eval (validation); test is the one evaluation on data/test.
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT=<scratch>/data (holds full/ and eval/)}"
PARTITION=${PARTITION:-gpuq}
GRES=${GRES:-gpu:nvidia_l40s:1}
CPU_PARTITION=${CPU_PARTITION:-standard}
TIME_SMALL=${TIME_SMALL:-06:00:00}
TIME_BASE=${TIME_BASE:-12:00:00}
DRY_RUN=${DRY_RUN:-0}
M1_CKPT=${M1_CKPT:-runs/20261105-0558_debug_small/checkpoints/ckpt_last.pt}
FINAL_CKPT=${FINAL_CKPT:-runs/20261118-0501_final/checkpoints/ckpt_last.pt}
IDM_CKPT=${IDM_CKPT:-runs/idm/idm.pt}
RUNS_DIR=${RUNS_DIR:-runs}
CONFIG=configs/train/debug.yaml
RUNS=(r0 placebo r0_seed1 r0_seed2 data_p12 data_p25 data_p50 x1_aug x3_sigma093 x4_base)
FINAL_STEP_FILE=ckpt_0050000.pt  # debug.yaml train.steps = 50k

run() {  # print or run a command; prints the job id when it submits
  if [ "$DRY_RUN" = 1 ]; then echo "$*" >&2; else "$@"; fi
}

data_jobs() {
  local act="source .venv/bin/activate"
  local jid
  jid=$(run sbatch --parsable -p "$CPU_PARTITION" -c 2 -t 01:00:00 -o runs/slurm-%j.out \
    --wrap "$act && python scripts/collect.py --config configs/data/test.yaml --workers 2 --set out_dir=$DATA_ROOT/test \
            && python scripts/validate_data.py $DATA_ROOT/test")
  [ "$DRY_RUN" = 1 ] && jid="<test job>"
  run sbatch --parsable -p "$CPU_PARTITION" -c 4 -t 04:00:00 -o runs/slurm-%j.out --dependency=afterok:"$jid" \
    --wrap "$act && python scripts/m2_data_stats.py --config $CONFIG --set data.root=$DATA_ROOT \
            --set 'data.dirs=[full]' --holdout eval test --out results/milestone2/data_full"
}

subsets() {
  local n i job d
  for n in 2 4 8; do
    d="$DATA_ROOT/full_p$((n * 100 / 16))"
    run mkdir -p "$d"
    for job in 0 1 2 3; do
      for ((i = 0; i < n; i++)); do
        run bash -c "ln -sf $DATA_ROOT/full/shard_w$(printf %03d $((job * 16 + i)))_*.h5 $d/"
      done
    done
  done
}

train() {  # train <name> <time> [--set ...]: one train.sbatch job on data/full unless a --set overrides data.dirs
  local name=$1 time=$2
  shift 2
  CONFIG=$CONFIG run sbatch --parsable --partition="$PARTITION" --gres="$GRES" --time="$time" \
    scripts/slurm/train.sbatch --set data.root="$DATA_ROOT" --set 'data.dirs=[full]' --set name="m2_$name" "$@"
}

train_jobs() {
  [ "$DRY_RUN" = 1 ] && echo "# each sbatch below runs with CONFIG=$CONFIG" >&2
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  train r0 "$TIME_SMALL"                                      # R0 = E6 100% = E7 seed 0
  train placebo "$TIME_SMALL" --set train.shuffle_actions=true  # E5: actions shuffled across samples
  train r0_seed1 "$TIME_SMALL" --set seed=1                   # E7
  train r0_seed2 "$TIME_SMALL" --set seed=2                   # E7
  train data_p12 "$TIME_SMALL" --set 'data.dirs=[full_p12]'   # E6 12.5%
  train data_p25 "$TIME_SMALL" --set 'data.dirs=[full_p25]'   # E6 25%
  train data_p50 "$TIME_SMALL" --set 'data.dirs=[full_p50]'   # E6 50%
  train x1_aug "$TIME_SMALL" --set train.aug_max=0.7          # E8 X1
  train x3_sigma093 "$TIME_SMALL" --set edm.sigma_data=0.93   # E8 X3 (from E2)
  train x4_base "$TIME_BASE" --set 'model.ch=[128,256,384]'   # E8 X4 (base width, batch 64 like R0)
}

gpu_eval() {  # gpu_eval <command> [time]: one eval.sbatch job (eval.sbatch execs CMD, so one command per job)
  [ "$DRY_RUN" = 1 ] && echo "CMD=\"$1\" \\" >&2
  CMD=$1 run sbatch --parsable --partition="$PARTITION" --gres="$GRES" --time="${2:-01:00:00}" scripts/slurm/eval.sbatch
}

single_step() {  # single_step <model> <out_dir> [--set ...]: the E4 windows (full val, target step >= 60)
  local model=$1 out=$2
  shift 2
  gpu_eval "python scripts/eval_single_step.py --config configs/eval/single_step.yaml --model $model --n 2048 \
--set 'data.dataset_dirs=[$DATA_ROOT/full]' --set min_step=60 --set out_dir=$out $*"
}

eval_jobs() {
  local model
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  for model in copy_last "$M1_CKPT" "$FINAL_CKPT"; do
    single_step "$model" results/milestone2/e4
  done
}

finished_ckpt() {  # finished_ckpt <name>: the newest m2_<name> run's final step file, or nothing
  local d
  for d in $(ls -d "$RUNS_DIR"/*_m2_"$1" 2>/dev/null | sort -r); do
    [ -f "$d/checkpoints/$FINAL_STEP_FILE" ] && { echo "$d/checkpoints/$FINAL_STEP_FILE"; return 0; }
  done
  return 0  # nothing printed: not finished (a non-zero status would end the script under set -e)
}

rollouts() {  # rollouts <model> <out_dir> [--set ...]: 64 data/eval trajectories, T=200 (configs/eval/rollouts.yaml)
  local model=$1 out=$2
  shift 2
  [ -f "$out/metrics.json" ] && return
  gpu_eval "python scripts/eval_rollouts.py --config configs/eval/rollouts.yaml --models $model \
--set 'dataset_dirs=[$DATA_ROOT/eval]' --set out_dir=$out $*"
}

post_eval_jobs() {
  local name ckpt tag models=()
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  for name in "${RUNS[@]}"; do
    ckpt=$(finished_ckpt "$name")
    if [ -z "$ckpt" ]; then
      [ "$DRY_RUN" = 1 ] || { echo "skip $name: no $FINAL_STEP_FILE yet" >&2; continue; }
      ckpt="$RUNS_DIR/<stamp>_m2_$name/checkpoints/$FINAL_STEP_FILE"  # dry run: show the commands anyway
    fi
    models+=("$ckpt")
    tag="$(basename "$(dirname "$(dirname "$ckpt")")")_${FINAL_STEP_FILE%.pt}"  # eval_single_step's model tag
    [ -f "results/milestone2/single_step/$tag/metrics.json" ] || single_step "$ckpt" results/milestone2/single_step
    rollouts "$ckpt" "runs/m2_eval/rollouts/$name"
    if [ "$name" = r0 ]; then  # X2: inference only
      [ -f "results/milestone2/single_step_n3/$tag/metrics.json" ] ||
        single_step "$ckpt" results/milestone2/single_step_n3 --set num_steps=3
      rollouts "$ckpt" runs/m2_eval/rollouts/r0_n3 --set num_steps=3
    fi
  done
  [ ${#models[@]} -gt 0 ] || return 0
  gpu_eval "python scripts/eval_counterfactual.py --config configs/eval/counterfactual.yaml \
--models copy_last ${models[*]} --set 'dataset_dirs=[$DATA_ROOT/eval]' --set idm=$IDM_CKPT \
--set out_dir=results/milestone2/counterfactual"
}

need_ckpt() {  # need_ckpt <name>: a finished run's checkpoint; stops the script if the run is not finished
  local ckpt
  ckpt=$(finished_ckpt "$1")
  if [ -z "$ckpt" ]; then
    [ "$DRY_RUN" = 1 ] || { echo "error: m2_$1 has no $FINAL_STEP_FILE in $RUNS_DIR" >&2; exit 1; }
    ckpt="$RUNS_DIR/<stamp>_m2_$1/checkpoints/$FINAL_STEP_FILE"
  fi
  echo "$ckpt"
}

e9_jobs() {
  local r0 x1
  r0=$(need_ckpt r0) x1=$(need_ckpt x1_aug)
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  gpu_eval "python scripts/m2_errors.py events --config configs/eval/m2_errors.yaml \
--models copy_last $r0 $x1 $FINAL_CKPT --set 'dataset_dirs=[$DATA_ROOT/eval]'"
  # nn reads every frame of the data/full train split (4.7M) once for all three models
  gpu_eval "python scripts/m2_errors.py nn --config configs/eval/m2_errors.yaml --models $FINAL_CKPT $r0 $x1 \
--set 'dataset_dirs=[$DATA_ROOT/eval]' --set 'nn.train_dirs=[$DATA_ROOT/full]'" 03:00:00
}

test_jobs() {  # every test eval writes under results/milestone2/test/; data/test is all held out (val_fraction 1)
  local name ckpt models=() names=()
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  for name in r0 r0_seed1 r0_seed2 x1_aug; do
    models+=("$(need_ckpt "$name")")
    names+=("$name")
  done
  models+=("$FINAL_CKPT")
  names+=(final)
  single_step copy_last results/milestone2/test/single_step --set "'data.dataset_dirs=[$DATA_ROOT/test]'" \
    --set data.val_fraction=1.0
  rollouts copy_last results/milestone2/test/rollouts/copy_last --set "'dataset_dirs=[$DATA_ROOT/test]'" --set n_videos=0
  for i in "${!models[@]}"; do
    ckpt=${models[$i]}
    single_step "$ckpt" results/milestone2/test/single_step --set "'data.dataset_dirs=[$DATA_ROOT/test]'" \
      --set data.val_fraction=1.0
    rollouts "$ckpt" "results/milestone2/test/rollouts/${names[$i]}" --set "'dataset_dirs=[$DATA_ROOT/test]'" \
      --set n_videos=0
  done
  gpu_eval "python scripts/eval_counterfactual.py --config configs/eval/counterfactual.yaml \
--models copy_last ${models[*]} --set 'dataset_dirs=[$DATA_ROOT/test]' --set idm=$IDM_CKPT \
--set out_dir=results/milestone2/test/counterfactual"
}

m1_test_jobs() {  # the M1 checkpoint gets the same three test evals; its counterfactuals go to their own dir
  [ "$DRY_RUN" = 1 ] || mkdir -p runs
  single_step "$M1_CKPT" results/milestone2/test/single_step --set "'data.dataset_dirs=[$DATA_ROOT/test]'" \
    --set data.val_fraction=1.0
  rollouts "$M1_CKPT" results/milestone2/test/rollouts/m1 --set "'dataset_dirs=[$DATA_ROOT/test]'" --set n_videos=0
  gpu_eval "python scripts/eval_counterfactual.py --config configs/eval/counterfactual.yaml \
--models $M1_CKPT --set 'dataset_dirs=[$DATA_ROOT/test]' --set idm=$IDM_CKPT \
--set out_dir=results/milestone2/test/counterfactual_m1"
}

curves() {  # train and val loss of every finished run, the M1 run and the final run (no job: reads tb/ only)
  local name pairs=()
  for name in "${RUNS[@]}"; do
    pairs+=("$name=$(dirname "$(dirname "$(need_ckpt "$name")")")")
  done
  pairs+=("m1=$(dirname "$(dirname "$M1_CKPT")")" "final=$(dirname "$(dirname "$FINAL_CKPT")")")
  run python scripts/m2_curves.py --runs "${pairs[@]}" --out results/milestone2/curves
}

case "${1:-}" in
  data) data_jobs ;;
  subsets) subsets ;;
  train) train_jobs ;;
  eval) eval_jobs ;;
  posteval) post_eval_jobs ;;
  e9) e9_jobs ;;
  test) test_jobs ;;
  m1test) m1_test_jobs ;;
  curves) curves ;;
  all) data_jobs; subsets; train_jobs; eval_jobs ;;
  *) echo "usage: $0 data|subsets|train|eval|posteval|e9|test|m1test|curves|all" >&2; exit 2 ;;
esac
