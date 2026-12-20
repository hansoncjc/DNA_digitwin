#!/bin/bash
# R4.1 master (CPU): submits one GPU job per measured target per evaluation.
# R41_CAMPAIGN=a (R4.1a, gpu-a40), b (R4.1b, ckpt-g2) or c (R4.1c, gpu-a40); the GPU partition is
# the campaign's unless R41_GPU_PARTITION is set. Run it from a checkout pinned
# at the commit it was started with (R41_REPO), so pulls into the working clone
# do not change the code of later GPU jobs; the targets are read from that
# checkout. Each campaign has its own run directory: nothing stops two masters
# on one directory (TIMELINE 1.2). Resubmit the same command from the same
# directory to resume (run_bo_resumable marks a cut-off evaluation ABANDONED).
#   sbatch -J r41a_master --export=ALL,R41_CAMPAIGN=a $R41_REPO/campaigns/r4.1-measured-all/run_r41.sbatch
# Startup checks only: sbatch --time=00:30:00 --export=ALL,R41_CAMPAIGN=a,R41_ARGS="--check-only" ...
# Smoke test: sbatch --time=04:00:00 --export=ALL,R41_CAMPAIGN=a,R41_ARGS="--smoke --steps 200000",R41_OUT=out_smoke ...
#SBATCH -J r41_master
#SBATCH -A zeelab
#SBATCH -p cpu-g2
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH --time=80:00:00
#SBATCH --signal=B:TERM@120
#SBATCH -o r41_master_%j.out
#SBATCH -e r41_master_%j.out

set -eo pipefail
: "${R41_CAMPAIGN:?set R41_CAMPAIGN=a, b or c}"
REPO=${R41_REPO:-/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin_r41}
export R41_VENV=/gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export MC_DFM_ROOT=${MC_DFM_ROOT:-/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM}
export R41_MODULES=cuda/11.8
R41_OUT=${R41_OUT:-Optimization_Results}

module load cuda/11.8
source "$R41_VENV"
export PYTHONPATH="$REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"

# 120 s before the walltime Slurm sends TERM to this shell (--signal above);
# run_forward_term passes it to python, which scancels its GPU jobs and exits.
. "$REPO/parallel/forward_term.sh"
run_forward_term python3 -u "$REPO/campaigns/r4.1-measured-all/run_r41.py" \
    --campaign "$R41_CAMPAIGN" --out "$R41_OUT" ${R41_ARGS:-}
