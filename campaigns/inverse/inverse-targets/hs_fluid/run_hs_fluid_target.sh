#!/bin/bash
# Fluid inverse-design target: HS_fluid.py then run_fluid_target.py in one job.
#
# Stage 1 — HOOMD hard-sphere fluid (diameter=1, no lipid shell)
# Stage 2 — sphere cut, pad to 100 sigma, average S(q)
#
# Usage (from the run directory; outputs are written there):
#   sbatch run_hs_fluid_target.sh 0.400          # sigma_HS = 1 (R6.6 target)
#   sbatch run_hs_fluid_target.sh 0.400 2        # sigma_HS = 2 (R7.1g-i target)
# The scripts are taken from $HS_REPO/campaigns/inverse/inverse-targets/hs_fluid
# when HS_REPO is set (sbatch --export=ALL,HS_REPO=<repo>), otherwise from the
# submit directory, as before. Settings: hs_fluid_settings.py (lengths x sigma_HS,
# times and dt x sigma_HS^2).

#SBATCH -J hs_core_tgt
#SBATCH -A zeelab
#SBATCH -p gpu-a40
#SBATCH -G 1
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH -o hs_fluid_core_target.%j.out
#SBATCH -e hs_fluid_core_target.%j.err

START_TIME=$(date +%s)
if [[ $# -lt 1 ]]; then
  echo "Usage: sbatch $0 <phi> [sigma_HS]    e.g. sbatch $0 0.400 2" >&2
  exit 2
fi
PHI="$1"
SIGMA_HS="${2:-1}"
SAXSFFT_ROOT="/gscratch/zeelab/hanson/codes/DNA_lipid_silica/saxs-fft"

echo "=================================================="
echo "HS FLUID CORE TARGET — HS_fluid.py + run_fluid_target.py"
echo "  phi = ${PHI}, sigma_HS = ${SIGMA_HS} sigma (no lipid shell)"
echo "  N = 17576, dt = 1e-4 x sigma_HS^2 (sets phi_eff)"
echo "  N_drop = 5000, N_grid = 600, L_box = 100 sigma"
echo "=================================================="
echo "Job ID:            ${SLURM_JOB_ID:-local}"
echo "Node:              ${SLURM_NODELIST:-local}"
echo "Start time:        $(date)"
echo "Submit dir:        ${SLURM_SUBMIT_DIR:-<unset>}"
echo "Working directory: $(pwd)"
echo ""

set +u
module load ssmc/miniconda/3.9
module load cuda/11.8.0
set -u

if [[ "${LD_LIBRARY_PATH:-}" != *cuda* ]]; then
    echo "FATAL: cuda module did not add a cuda dir to LD_LIBRARY_PATH." >&2
    exit 97
fi

source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export PYTHONPATH="${SAXSFFT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Python:         $(which python3)"
echo "Python version: $(python3 --version)"
echo ""

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  cd "$SLURM_SUBMIT_DIR"
fi
if [[ -n "${HS_REPO:-}" ]]; then
  HS_DIR="${HS_REPO}/campaigns/inverse/inverse-targets/hs_fluid"
else
  HS_DIR="$(pwd)"
fi
if [[ ! -f "${HS_DIR}/HS_fluid.py" ]]; then
  echo "FATAL: HS_fluid.py not found in ${HS_DIR}" >&2
  exit 1
fi
echo "Scripts:        ${HS_DIR}"
if [[ -n "${HS_REPO:-}" ]]; then
  echo "Commit:         $(git -C "${HS_REPO}" log -1 --format=%H)"
  git -C "${HS_REPO}" status --short --untracked-files=no
fi
TRAJ=$(python3 "${HS_DIR}/hs_fluid_settings.py" traj "${PHI}" "${SIGMA_HS}")

echo "=================================================="
echo "STAGE 1: STARTING HS_fluid.py"
echo "=================================================="
python3 "${HS_DIR}/HS_fluid.py" "${PHI}" --sigma-hs "${SIGMA_HS}"
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "FATAL: HS_fluid.py failed with exit code $EXIT_CODE" >&2
    exit $EXIT_CODE
fi

if [[ ! -f "${TRAJ}" ]]; then
    echo "FATAL: trajectory not found after stage 1: ${TRAJ}" >&2
    exit 1
fi

echo ""
echo "=================================================="
echo "STAGE 2: STARTING run_fluid_target.py"
echo "=================================================="
python3 "${HS_DIR}/run_fluid_target.py" "${TRAJ}" --phi "${PHI}" --sigma-hs "${SIGMA_HS}" --out-dir "$(pwd)"
EXIT_CODE=$?

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINS=$(( (DURATION % 3600) / 60 ))
SECS=$((DURATION % 60))

echo ""
echo "=================================================="
echo "HS FLUID TARGET COMPLETE"
echo "=================================================="
echo "End time: $(date)"
printf "Total runtime: %02d:%02d:%02d\n" $HOURS $MINS $SECS
echo "Exit code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "Run completed successfully"
else
    echo "Run failed with exit code $EXIT_CODE"
fi

exit $EXIT_CODE
