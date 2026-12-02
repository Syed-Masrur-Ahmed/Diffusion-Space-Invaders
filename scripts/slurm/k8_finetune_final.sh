#!/bin/bash
# K=8 fine-tune of the final model: widen runs/20261118-0501_final (base U-Net, K=4, 200k steps) to K=8 and train
# 40k more steps (configs/train/final_k8.yaml), then compare it with the K=4 final model. Run from the repo root on
# Discovery:
#
#   DRY_RUN=1 bash scripts/slurm/k8_finetune_final.sh    # print what it would do, submit nothing
#   bash scripts/slurm/k8_finetune_final.sh              # widen (on this node, CPU, ~1 min), then submit 2 jobs
#   bash scripts/slurm/k8_finetune_final.sh eval         # what the eval job runs (also rerunnable on a GPU node)
#
# Rerunning is safe: it widens only if no final_k8 run exists, resumes an unfinished run (--resume auto), and the
# eval skips outputs that exist. The eval job scores the final model and the fine-tune at +20k and +40k steps:
# - single-step: 2,048 data/full val targets at step >= 60, Euler N=2 (as Milestone 2 E4);
# - rollouts: 64 data/eval trajectories, start 32, T=200, at N=2 (as CP6-A; the K=4 row is results/cp6/rollouts/
#   final_n2) and at N=1 (the browser demo's setting);
# - counterfactual controllability at N=2 with the CP5-A IDM (as the CP6-C ablations).
# Outputs go to runs/k8_ft_final/; the eval job's log ends with a summary table.
#
# Settings: DATA_ROOT, PARTITION (gpuq), GRES (gpu:nvidia_l40s:1), DRY_RUN=1, SRC (the K=4 checkpoint), IDM_CKPT.
set -euo pipefail
DATA_ROOT=${DATA_ROOT:-/dartfs-hpc/scratch/f0079km/wm/data}
PARTITION=${PARTITION:-gpuq}
GRES=${GRES:-gpu:nvidia_l40s:1}
DRY_RUN=${DRY_RUN:-0}
SRC=${SRC:-runs/20261118-0501_final/checkpoints/ckpt_last.pt}
IDM_CKPT=${IDM_CKPT:-runs/idm/idm.pt}
NAME=final_k8
CONFIG=configs/train/$NAME.yaml
OUT=runs/k8_ft_final
STEPS=(0020000 0040000)

run_dir() { ls -d runs/*_"$NAME" 2>/dev/null | sort | tail -1 || true; }  # newest runs/<stamp>_final_k8

tag() { echo "$(basename "$(dirname "$(dirname "$1")")")_$(basename "$1" .pt)"; }  # eval scripts' model tag

evaluate() {
  local run ckpt steps models=("$SRC")
  run=$(run_dir)
  for steps in "${STEPS[@]}"; do models+=("$run/checkpoints/ckpt_$steps.pt"); done
  for ckpt in "${models[@]}"; do
    [ -f "$ckpt" ] || { echo "missing $ckpt" >&2; exit 1; }
    [ -f "$OUT/single_step/$(tag "$ckpt")/metrics.json" ] || python scripts/eval_single_step.py \
      --config configs/eval/single_step.yaml --model "$ckpt" --n 2048 --set "data.dataset_dirs=[$DATA_ROOT/full]" \
      --set min_step=60 --set num_steps=2 --set data.num_workers=4 --set "out_dir=$OUT/single_step"
    for n in 1 2; do
      [ "$ckpt" = "$SRC" ] && [ $n = 2 ] && continue  # K=4 at N=2 is results/cp6/rollouts/final_n2
      [ -f "$OUT/rollouts/n$n/$(tag "$ckpt")/metrics.json" ] || python scripts/eval_rollouts.py \
        --config configs/eval/rollouts.yaml --models "$ckpt" --set "dataset_dirs=[$DATA_ROOT/eval]" --set n_videos=0 \
        --set num_steps=$n --set "out_dir=$OUT/rollouts/n$n/$(tag "$ckpt")"
    done
  done
  # One call per K (eval_counterfactual.py needs one K per call). The branch rows are the same for every
  # K <= min_step (32), so the two calls score the same branches, as in the CP6-C ablations.
  [ -f "$OUT/counterfactual/k4/metrics.json" ] || python scripts/eval_counterfactual.py \
    --config configs/eval/counterfactual.yaml --models "$SRC" --set "dataset_dirs=[$DATA_ROOT/eval]" \
    --set num_steps=2 --set "idm=$IDM_CKPT" --set "out_dir=$OUT/counterfactual/k4"
  [ -f "$OUT/counterfactual/k8/metrics.json" ] || python scripts/eval_counterfactual.py \
    --config configs/eval/counterfactual.yaml --models "${models[@]:1}" --set "dataset_dirs=[$DATA_ROOT/eval]" \
    --set num_steps=2 --set "idm=$IDM_CKPT" --set "out_dir=$OUT/counterfactual/k8"
  python - "$OUT" "$(tag "$SRC")" "$(tag "${models[1]}")" "$(tag "${models[2]}")" <<'EOF'
import json, sys
out, *tags = sys.argv[1:]
load = lambda p: json.load(open(p))
cf = {**load(f"{out}/counterfactual/k4/metrics.json")["results"], **load(f"{out}/counterfactual/k8/metrics.json")["results"]}
rollout = lambda n, t: next(iter(load(n == 2 and t == tags[0] and "results/cp6/rollouts/final_n2/metrics.json"
                                      or f"{out}/rollouts/n{n}/{t}/metrics.json")["models"].values()))["report"]
print(f"\n{'model':34s} {'1-step PSNR':>11s} {'LPIPS':>7s} | {'N=2 PSNR h=10':>13s} {'h=50':>6s} {'h=200':>6s} "
      f"{'LPIPS h=200':>11s} | {'N=1 PSNR h=50':>13s} {'h=200':>6s} | {'ordered':>7s} {'fire':>5s} {'IDM move':>8s}")
for t, label in zip(tags, ["final (K=4)", "final_k8 +20k", "final_k8 +40k"]):
    s = load(f"{out}/single_step/{t}/metrics.json")["metrics"]
    r2, r1 = rollout(2, t), rollout(1, t)
    c = next(v for k, v in cf.items() if k.startswith(t + "@"))
    ordered = f"{round(c['ordering_accuracy_real_ordered'] * c['n_real_ordered'])}/{c['n_real_ordered']}"
    p = lambda r, h: r["psnr"][h]["mean"]
    print(f"{label:34s} {s['psnr']['mean']:>11.2f} {s['lpips']['mean']:>7.4f} | {p(r2, '10'):>13.2f} {p(r2, '50'):>6.2f} "
          f"{p(r2, '200'):>6.2f} {r2['lpips']['200']['mean']:>11.4f} | {p(r1, '50'):>13.2f} {p(r1, '200'):>6.2f} | "
          f"{ordered:>7s} {c['fire_response']['p']:>5.3f} {c['idm']['move'] if c.get('idm') else float('nan'):>8.3f}")
EOF
}

submit() {  # submit <env assignment> <sbatch args...>: print in a dry run, else submit and echo the job id
  if [ "$DRY_RUN" = 1 ]; then echo "$1 sbatch ${*:2}" >&2; echo DRY; else env "$1" sbatch --parsable "${@:2}"; fi
}

if [ "${1:-}" = eval ]; then evaluate; exit; fi

[ -f "$SRC" ] || [ "$DRY_RUN" = 1 ] || { echo "missing $SRC" >&2; exit 1; }
if [ -z "$(run_dir)" ]; then
  widen=(python scripts/widen_context.py --config "$CONFIG" --from "$SRC" --set "data.root=$DATA_ROOT")
  if [ "$DRY_RUN" = 1 ]; then echo "${widen[*]}" >&2; else source .venv/bin/activate; "${widen[@]}"; fi
else
  echo "found $(run_dir): not widening again" >&2
fi
dep=()
if [ ! -f "$(run_dir)/checkpoints/ckpt_0040000.pt" ]; then
  job=$(submit "CONFIG=$CONFIG" --partition="$PARTITION" --gres="$GRES" --time=20:00:00 \
    scripts/slurm/train.sbatch --set "data.root=$DATA_ROOT")
  echo "training job $job (40k steps, ~8-10 h)" >&2
  [ "$DRY_RUN" = 1 ] || dep=(--dependency=afterok:$job)
else
  echo "skip training: $(run_dir) finished 40k steps" >&2
fi
job=$(submit "CMD=bash scripts/slurm/k8_finetune_final.sh eval" --partition="$PARTITION" --gres="$GRES" \
  --time=04:00:00 ${dep[@]+"${dep[@]}"} scripts/slurm/eval.sbatch)
echo "eval job $job; its log is runs/slurm-$job.out" >&2
