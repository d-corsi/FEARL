#!/bin/bash
#SBATCH --partition=ava_f.p
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --array=0-9
#SBATCH --job-name=microfearl_drl
#SBATCH --output=DRL/logs/slurm_microfearl_%A_%a.out
#SBATCH --error=DRL/logs/slurm_microfearl_%A_%a.err

# ─────────────────────────────────────────────────────────────────────────────
# MicroFEARL-DRL sweep v2 — PPO on PyStretchNav (prompt + safety, no teacher).
#
# v1 post-mortem (50M async run, best SR 54%):
#   n_steps=1024 × 48 envs = 49 152 samples/rollout with batch=512, epochs=5
#   → 480 gradient steps on stale data per update (working local run uses 20).
#   Value function never learned (loss ~0.02 vs ~0.2 locally).
#   ent_coef_final=0.0 collapsed entropy to ~0.4 before convergence.
#
# v2 fixes applied to ALL jobs:
#   n_steps   : 1024 → 256   (same as the local run that hit 87.5%)
#   batch_size: 512  → 2048  (scales with env count; keeps ~60 grad steps/update)
#   n_epochs  : base 10       (safe with larger batch)
#   ent_final : ≥ 0.005       (non-zero floor to prevent entropy collapse)
#   total_steps: 200M         (~21 h at 2600 fps; best checkpoint always saved)
#
# Grad steps/update: (48 × 256) / 2048 × n_epochs = 60 for ep=10 (v1 was 480).
#
# Axes explored (on top of v2 base):
#   n_epochs   : 5 / 10 / 15
#   ent_coef   : 0.05→0.005 / 0.03→0.002
#   hidden_dim : 64 / 128 / 256
#   depth      : 2 / 4
#   context_dim: 8 / 16 / 32
#   lr         : 3e-4 / 1e-3
#   seed       : 0 / 1
#
# Job | ep | ent_init→final | hidden | depth | ctx | lr   | seed | note
# ----+----+----------------+--------+-------+-----+------+------+----------------
#   0 |  5 | 0.05 → 0.005  |   64   |   2   |   8 | 3e-4 |   0  | baseline (v2)
#   1 | 10 | 0.05 → 0.005  |   64   |   2   |   8 | 3e-4 |   0  | more epochs
#   2 | 15 | 0.05 → 0.005  |   64   |   2   |   8 | 3e-4 |   0  | even more epochs
#   3 | 10 | 0.03 → 0.002  |   64   |   2   |   8 | 3e-4 |   0  | lower/stable ent
#   4 | 10 | 0.05 → 0.005  |  128   |   2   |  16 | 3e-4 |   0  | bigger trunk+ctx
#   5 | 10 | 0.05 → 0.005  |   64   |   4   |   8 | 3e-4 |   0  | deeper backbone
#   6 | 10 | 0.03 → 0.002  |  128   |   4   |  16 | 3e-4 |   0  | max cap + stable ent
#   7 | 10 | 0.05 → 0.005  |   64   |   2   |   8 | 3e-4 |   1  | baseline seed=1
#   8 | 10 | 0.05 → 0.005  |   64   |   2   |   8 | 1e-3 |   0  | higher lr
#   9 | 10 | 0.03 → 0.002  |  256   |   4   |  32 | 3e-4 |   0  | maximum capacity
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

mkdir -p DRL/logs DRL/checkpoints

# --- Per-job isolated caches ---
CACHE_ROOT="/home/dcorsi/Research/cache"
JOB_CACHE="${CACHE_ROOT}/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$JOB_CACHE"

export HOME="${JOB_CACHE}/home"
export XDG_CACHE_HOME="${JOB_CACHE}/xdg"
export TMPDIR="${JOB_CACHE}/tmp"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR"

export CUDA_CACHE_PATH="${JOB_CACHE}/cuda"
mkdir -p "$CUDA_CACHE_PATH"
export CUDA_CACHE_MAXSIZE=2147483648

# --- Conda + project root ---
source /home/dcorsi/miniconda3/etc/profile.d/conda.sh
conda activate FEARL
cd /home/dcorsi/Research/SafeVLA
export PYTHONPATH="/home/dcorsi/Research/SafeVLA:${PYTHONPATH:-}"

# --- Shared base hyperparameters (v2 fixed) ---
EPOCHS=10; ENT=0.05; ENT_FINAL=0.005; LR=3e-4
HIDDEN=64; DEPTH=2; CTX=8; SEED=0

case "${SLURM_ARRAY_TASK_ID}" in
  0) EPOCHS=5;                                                                  TAG="ep5_ent005_h64_d2_s0"   ;;
  1)                                                                            TAG="ep10_ent005_h64_d2_s0"  ;;
  2) EPOCHS=15;                                                                 TAG="ep15_ent005_h64_d2_s0"  ;;
  3) ENT=0.03;  ENT_FINAL=0.002;                                                TAG="ep10_ent003_h64_d2_s0"  ;;
  4) HIDDEN=128; CTX=16;                                                        TAG="ep10_ent005_h128_d2_s0" ;;
  5) DEPTH=4;                                                                   TAG="ep10_ent005_h64_d4_s0"  ;;
  6) HIDDEN=128; DEPTH=4; CTX=16; ENT=0.03; ENT_FINAL=0.002;                   TAG="ep10_ent003_h128_d4_s0" ;;
  7) SEED=1;                                                                    TAG="ep10_ent005_h64_d2_s1"  ;;
  8) LR=1e-3;                                                                   TAG="ep10_ent005_h64_d2_lr3"  ;;
  9) HIDDEN=256; DEPTH=4; CTX=32; ENT=0.03; ENT_FINAL=0.002;                   TAG="ep10_ent003_h256_d4_s0" ;;
esac

LOG="DRL/logs/microfearl_drl_${TAG}.log"
CKPT="DRL/checkpoints/MicroFEARL_pystretch_${TAG}.pth"

echo "=== $(date)  START: ${TAG} ===" | tee -a "$LOG"

python -u DRL/train_ppo_microfearl.py \
    --env            pystretch          \
    --async-envs                        \
    --num-envs       48                 \
    --total-steps    200000000          \
    --n-steps        256                \
    --n-epochs       "${EPOCHS}"        \
    --batch-size     2048               \
    --lr             "${LR}"            \
    --gamma          0.99               \
    --gae-lambda     0.95               \
    --clip-range     0.2                \
    --vf-coef        0.5                \
    --ent-coef       "${ENT}"           \
    --ent-coef-final "${ENT_FINAL}"     \
    --max-grad-norm  0.5                \
    --lang-embed-dim 32                 \
    --backbone-depth "${DEPTH}"         \
    --context-dim    "${CTX}"           \
    --hidden-dim     "${HIDDEN}"        \
    --dropout        0.1                \
    --eval-episodes  100                \
    --seed           "${SEED}"          \
    --save           "${CKPT}"          \
    >> "$LOG" 2>&1

echo "=== $(date)  DONE:  ${TAG} ===" | tee -a "$LOG"
