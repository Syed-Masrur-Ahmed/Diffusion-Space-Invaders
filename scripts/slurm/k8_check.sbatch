#!/bin/bash
# CP6-C K=8 check: teacher-forced single-step metrics for copy-last, K=1, K=4 and K=8 on the same data/debug val
# targets (min_step 60 makes the target set independent of K). Run from the repo root:
#
#   sbatch scripts/slurm/k8_check.sbatch     # results in runs/k8_check/<model>/; committed copies in results/cp6/k8_check/
#
# DATA_ROOT overrides the data directory.
#SBATCH --job-name=wm-k8check
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate

DATA_ROOT=${DATA_ROOT:-/dartfs-hpc/scratch/f0079km/wm/data}
OUT=runs/k8_check
COMMON=(--config configs/eval/single_step.yaml --n 2048
        --set "data.dataset_dirs=[$DATA_ROOT/debug]" --set min_step=60
        --set num_steps=2 --set cfg_scale=1 --set data.num_workers=4 --set out_dir=$OUT)

python scripts/eval_single_step.py "${COMMON[@]}" --model copy_last
for ckpt in runs/*_ablate_k1/checkpoints/ckpt_0050000.pt \
            runs/20261117-0431_debug_aug/checkpoints/ckpt_0050000.pt \
            runs/*_ablate_k8/checkpoints/ckpt_0050000.pt; do
  python scripts/eval_single_step.py "${COMMON[@]}" --model "$ckpt"
done

python - <<'EOF'
import json, glob
print(f"{'model':45s} {'K':>2s} {'n':>5s}  {'PSNR':>14s}  {'SSIM':>16s}  {'LPIPS':>16s}")
for f in sorted(glob.glob("runs/k8_check/*/metrics.json")):
    r = json.load(open(f)); m = r["metrics"]
    s = lambda k, d: f"{m[k]['mean']:.{d}f} ± {m[k]['ci95']:.{d}f}"
    print(f"{f.split('/')[2]:45s} {r['K']:>2d} {r['n']:>5d}  {s('psnr', 2):>14s}  {s('ssim', 4):>16s}  {s('lpips', 4):>16s}")
EOF
