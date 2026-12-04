# Milestone 2 notebook

`radiant_descent_milestone2.ipynb` is the Milestone 2 notebook. It builds every table and figure from the
saved results in `results/milestone2/`, which are in git, so it needs no dataset, no checkpoint and no GPU.
Running all cells takes a few seconds.

## Setup

Use Python 3.13. pygame has no 3.14 wheels on macOS.

```bash
git clone https://github.com/Syed-Masrur-Ahmed/Diffusion-Space-Invaders.git
cd Diffusion-Space-Invaders
uv venv --python 3.13 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
# or: bash setup.sh && source .venv/bin/activate     (needs python3.13 on PATH)
```

Then install PyTorch for your machine with the command from
[pytorch.org](https://pytorch.org/get-started/locally/). The CPU build is enough.

## Run

```bash
jupyter notebook notebooks/radiant_descent_milestone2.ipynb    # then Run All
# or, headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/radiant_descent_milestone2.ipynb
```

The notebook finds the repo root on its own, so you can start Jupyter from any folder inside the repo.

## Optional: re-run the checks in section 3

By default (`RUN_CHECKS = False` in the setup cell), the E1-E3 cells show their saved results. To recompute
them, you need the debug dataset:

1. Download `data/debug` (740 MB) from
   [Google Drive](https://drive.google.com/file/d/1SRgxvCyY3Drwo1DSyvv34Q1z6UBD5LgD/view?usp=drive_link)
   and unpack it so the shards are at `data/debug/shard_w*.h5`.
2. Set `RUN_CHECKS = True` in the setup cell and run the notebook again.

E3 trains for 2,000 steps and took about an hour on an Apple M4 (MPS). The
recomputed results overwrite the files in `results/milestone2/e1` to `e3`.

Everything else (the training runs, evaluations on the full 5M-step dataset, and the test set) ran on
Dartmouth College's GPU cluster and is only shown from the saved results. The commands are in
`scripts/slurm/`.
