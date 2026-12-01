#!/bin/bash
# K=8 fine-tune pilot: does widening a trained K=4 model to K=8 and fine-tuning recover the K=8 gain that training
# from scratch gives? Small U-Net, data/debug. Run from the repo root on Discovery:
#
#   DRY_RUN=1 bash scripts/slurm/k8_finetune_pilot.sh    # print what it would do, submit nothing
#   bash scripts/slurm/k8_finetune_pilot.sh              # widen (on this node, CPU, seconds), then submit 2 jobs
#   bash scripts/slurm/k8_finetune_pilot.sh eval         # what the eval job runs (also rerunnable on a GPU node)
#
# 1. scripts/widen_context.py turns runs/20261117-0431_debug_aug (K=4, seed 0, 50k steps) into step 0 of the K=8 run
#    ft_k8_pilot (configs/train/ft_k8_pilot.yaml). It starts out predicting exactly what the K=4 model does.
# 2. A training job fine-tunes it for 20k steps (~1 h on an L40S).
# 3. An eval job scores it at 10k and 20k fine-tune steps with the k8_seed.sh settings (Euler N=2, w=1):
#    64 data/eval rollouts (start 32, T=100) and 2,048 data/debug single-step targets at step >= 60. Its log ends
#    with a table next to the committed references in results/cp6/k8_seed/ (K=4 and K=8 from scratch, 2 seeds).
# Outputs go to runs/k8_ft_pilot/.
#
# Settings: DATA_ROOT, PARTITION (gpuq), GRES (gpu:nvidia_l40s:1), DRY_RUN=1.
set -euo pipefail
DATA_ROOT=${DATA_ROOT:-/dartfs-hpc/scratch/f0079km/wm/data}
PARTITION=${PARTITION:-gpuq}
GRES=${GRES:-gpu:nvidia_l40s:1}
DRY_RUN=${DRY_RUN:-0}
NAME=ft_k8_pilot
CONFIG=configs/train/$NAME.yaml
SRC=runs/20261117-0431_debug_aug/checkpoints/ckpt_0050000.pt
OUT=runs/k8_ft_pilot
REF=results/cp6/k8_seed

run_dir() { ls -d runs/*_"$NAME" 2>/dev/null | sort | tail -1 || true; }  # newest runs/<stamp>_ft_k8_pilot

evaluate() {
  local run step ckpt
  run=$(run_dir)
  for step in 0010000 0020000; do
    ckpt=$run/checkpoints/ckpt_$step.pt
    [ -f "$ckpt" ] || { echo "missing $ckpt" >&2; exit 1; }
    [ -f "$OUT/rollouts/${NAME}_$step/metrics.json" ] || python scripts/eval_rollouts.py \
      --config configs/eval/rollouts.yaml --models "$ckpt" --set "dataset_dirs=[$DATA_ROOT/eval]" --set T=100 \
      --set n=64 --set n_videos=0 --set num_steps=2 --set cfg_scale=1 --set "out_dir=$OUT/rollouts/${NAME}_$step"
    [ -f "$OUT/single_step/$(basename "$run")_ckpt_$step/metrics.json" ] || \
      python scripts/eval_single_step.py --config configs/eval/single_step.yaml --model "$ckpt" --n 2048 \
      --set "data.dataset_dirs=[$DATA_ROOT/debug]" --set min_step=60 --set num_steps=2 --set cfg_scale=1 \
      --set data.num_workers=4 --set "out_dir=$OUT/single_step"
  done
  python - "$OUT" "$REF" "$NAME" <<'EOF'
import glob, json, sys
out, ref, name = sys.argv[1:]
rows = [(f"{n} (scratch)", f"{ref}/rollouts/{n}", f"{ref}/single_step/*_{n}_ckpt_*")
        for n in ["debug_aug", "debug_aug_seed1", "ablate_k8", "ablate_k8_seed1"]]
rows += [(f"{name} +{s // 1000}k", f"{out}/rollouts/{name}_{s:07d}", f"{out}/single_step/*_{name}_ckpt_{s:07d}")
         for s in (10000, 20000)]
print(f"\n{'model':26s} {'K':>2s}  {'1-step PSNR':>12s} {'LPIPS':>7s}  {'PSNR h=10':>10s} {'h=50':>12s} {'h=100':>12s}  {'LPIPS h=50':>10s} {'h=100':>7s}")
for label, roll, single in rows:
    m = next(iter(json.load(open(f"{roll}/metrics.json"))["models"].values()))
    p, l = m["report"]["psnr"], m["report"]["lpips"]
    s = json.load(open(glob.glob(f"{single}/metrics.json")[0]))["metrics"]
    f = lambda d, h: f"{d[h]['mean']:.2f} ± {d[h]['ci95']:.2f}"
    print(f"{label:26s} {m['K']:>2d}  {s['psnr']['mean']:>12.2f} {s['lpips']['mean']:>7.4f}  {p['10']['mean']:>10.2f} "
          f"{f(p, '50'):>12s} {f(p, '100'):>12s}  {l['50']['mean']:>10.4f} {l['100']['mean']:>7.4f}")
EOF
}

submit() {  # submit <env assignment> <sbatch args...>: print in a dry run, else submit and echo the job id
  if [ "$DRY_RUN" = 1 ]; then echo "$1 sbatch ${*:2}" >&2; echo DRY; else env "$1" sbatch --parsable "${@:2}"; fi
}

if [ "${1:-}" = eval ]; then evaluate; exit; fi

[ -f "$SRC" ] || { echo "missing $SRC" >&2; exit 1; }
if [ -z "$(run_dir)" ]; then
  widen=(python scripts/widen_context.py --config "$CONFIG" --from "$SRC" --set "data.root=$DATA_ROOT")
  if [ "$DRY_RUN" = 1 ]; then echo "${widen[*]}" >&2; else source .venv/bin/activate; "${widen[@]}"; fi
else
  echo "found $(run_dir): not widening again" >&2
fi
dep=()
if [ ! -f "$(run_dir)/checkpoints/ckpt_0020000.pt" ]; then
  job=$(submit "CONFIG=$CONFIG" --partition="$PARTITION" --gres="$GRES" --time=03:00:00 \
    scripts/slurm/train.sbatch --set "data.root=$DATA_ROOT")
  echo "training job $job" >&2
  [ "$DRY_RUN" = 1 ] || dep=(--dependency=afterok:$job)
else
  echo "skip training: $(run_dir) finished 20k steps" >&2
fi
job=$(submit "CMD=bash scripts/slurm/k8_finetune_pilot.sh eval" --partition="$PARTITION" --gres="$GRES" \
  --time=01:30:00 ${dep[@]+"${dep[@]}"} scripts/slurm/eval.sbatch)
echo "eval job $job; its log is runs/slurm-$job.out" >&2
