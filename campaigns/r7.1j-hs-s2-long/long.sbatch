#!/bin/bash
# R7.1j: one GPU job per point (array 0-2 = g54, h86, i67 of long_config.POINTS).
# Run from the campaign working directory, with R71J_REPO set to the pinned checkout:
#   sbatch --export=ALL,R71J_REPO=$REPO $REPO/campaigns/r7.1j-hs-s2-long/long.sbatch
# S(q) and loss again on a finished trajectory (add --array=I for one point):
#   sbatch --export=ALL,R71J_REPO=$REPO,SCORE_ONLY=1 $REPO/campaigns/r7.1j-hs-s2-long/long.sbatch
#SBATCH -J r71j_long
#SBATCH -A zeelab
#SBATCH -p gpu-l40
#SBATCH -G 1
#SBATCH --array=0-2
#SBATCH --time=04:00:00
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH -o long_%A_%a.out
#SBATCH -e long_%A_%a.out

set -eo pipefail
REPO=${R71J_REPO:?set R71J_REPO to the pinned checkout}
VENV=/gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
MC_DFM_ROOT=${MC_DFM_ROOT:-/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM}

module load cuda/11.8
source "$VENV"
export PYTHONPATH="$REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name --format=csv || true
date

ARGS=()
if [[ -n "${SCORE_ONLY:-}" ]]; then ARGS=(--score-only); fi
python3 "$REPO/campaigns/r7.1j-hs-s2-long/run_long.py" \
    --index "$SLURM_ARRAY_TASK_ID" --out "${LONG_OUT:-long}" "${ARGS[@]}"
date
