#!/bin/bash
# TIMELINE 2.10: one GPU job per point (array 0-6 = low_u0_config.POINTS; 7 is the 0a smoke point).
# Run from the campaign working directory, with LOWU0_REPO set to the pinned checkout:
#   sbatch --export=ALL,LOWU0_REPO=$REPO $REPO/campaigns/low-u0-check/low_u0.sbatch
# Smoke test (one point for 200 tau, and the 0a point):
#   sbatch --array=1,7 --time=00:40:00 --export=ALL,LOWU0_REPO=$REPO,LOWU0_OUT=smoke,LOWU0_STEPS=200000 $REPO/campaigns/low-u0-check/low_u0.sbatch
# result.json and S(q) again on a finished run: add LOWU0_SCORE_ONLY=1 and --array=I
#SBATCH -J low_u0
#SBATCH -A zeelab
#SBATCH -p gpu-a40
#SBATCH -G 1
#SBATCH --array=0-6
#SBATCH --time=10:00:00
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH -o low_u0_%A_%a.out
#SBATCH -e low_u0_%A_%a.out

set -eo pipefail
REPO=${LOWU0_REPO:?set LOWU0_REPO to the pinned checkout}
VENV=/gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
MC_DFM_ROOT=${MC_DFM_ROOT:-/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM}

module load cuda/11.8
source "$VENV"
export PYTHONPATH="$REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name --format=csv || true
date

ARGS=()
if [[ -n "${LOWU0_STEPS:-}" ]]; then ARGS+=(--steps "$LOWU0_STEPS"); fi
if [[ -n "${LOWU0_SCORE_ONLY:-}" ]]; then ARGS+=(--score-only); fi
python3 -u "$REPO/campaigns/low-u0-check/run_low_u0.py" \
    --index "$SLURM_ARRAY_TASK_ID" --out "${LOWU0_OUT:-low_u0}" "${ARGS[@]}"
date
