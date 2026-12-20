#!/bin/bash
# R4.1c, before the BO: one full-length simulation at the stiffest corner of its box (stiff_check.py).
#   sbatch --export=ALL,R41_REPO=$R41_REPO $R41_REPO/campaigns/r4.1-measured-all/stiff_check.sbatch
# Exit code 1 (job FAILED) if a check fails; the checks are in stiff_check/stiffest/stiff_result.json.
#SBATCH -J r41c_stiff
#SBATCH -A zeelab
#SBATCH -p gpu-a40
#SBATCH -G 1
#SBATCH --time=06:00:00
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH -o r41c_stiff_%j.out
#SBATCH -e r41c_stiff_%j.out

set -eo pipefail
REPO=${R41_REPO:?set R41_REPO to the pinned checkout}
MC_DFM_ROOT=${MC_DFM_ROOT:-/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM}

module load cuda/11.8
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export PYTHONPATH="$REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name --format=csv || true
python3 -u "$REPO/campaigns/r4.1-measured-all/stiff_check.py" --out stiff_check ${R41_ARGS:-}
