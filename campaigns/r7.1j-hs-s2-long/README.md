# R7.1j: the best evaluations of R7.1g–i at twice the length

TIMELINE task 4.5 (author, 2026-12-01). Fixed points, no BO and no mapping:
U0, r0, n, m are taken at full precision from the original
`sim_params_d0.csv`. Question: do the droplets merge in a longer run, and does
the low-q residual (x = q/q1 < 0.7) drop?

| index | id | original | r0 | U0 | λ_old (`lambda_shift`) |
|---|---|---|---|---|---|
| 0 | g54 | R7.1g eval 54 | 2.282 | 1.844 | 1 |
| 1 | h86 | R7.1h eval 86 | 3.500 | 1.406 | 0 |
| 2 | i67 | R7.1i eval 67 | 2.253 | 1.871 | 2 |

- Each from scratch, 45,000,000 steps (900 frames; R7.1g–i: 22,500,000, 450),
  seed 42, N 5000, density 0.005, other settings the forward-model defaults.
  `simulation.py`, `scattering.py` and `metrics.py` are unchanged from `475f461`
  (the commit of R7.1g–i) to `97a3081` (the base of this campaign).
- Two S(q) windows of the same trajectory, computed in the same job on the same
  node: `f350_445` (the frames of the original runs) and `f800_895` (the last 100
  frames), every 5th frame. The effect of the length is the difference between
  them. New run against old run is a check only: GPU reruns are not guaranteed
  bitwise repeatable (R6.9 control: M4 0.233 against 0.190).
- One run per point: no error estimate.
- GPU jobs on `gpu-l40` (author, 2026-12-01; R7.1g–i ran on `ckpt-all`), 4 h,
  10G, no requeue. Expected about 1 h each, from 1803–1946 s for the originals
  (estimate).
- Code copy: `DNA_digitwin_r7ghi`, updated to the commit of this campaign
  (author, 2026-12-01). From then on it is no longer at `475f461`, the commit
  R7.1g–i ran at; those runs are complete (100 of 100 each).

## Submission (commands for the author)

1. Locally: commit and push.

2. On klone, the code copy and the run folder:

```bash
R71J_REPO=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin_r7ghi
R71J_RUN=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/inverse/r7/r7.1j-hs-s2-long
squeue -u "$USER"                                          # no job may still use the copy
git -C "$R71J_REPO" status --short --untracked-files=no    # must print nothing
git -C "$R71J_REPO" pull --ff-only
git -C "$R71J_REPO" log -1 --oneline                       # must be the R7.1j commit
mkdir -p "$R71J_RUN"
```

3. Check on a CPU node (`salloc -A zeelab -p cpu-g2 -c 2 --mem 8G -t 1:00:00`;
   set `R71J_REPO` again in the new shell):

```bash
module load cuda/11.8
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export MC_DFM_ROOT=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM
export PYTHONPATH="$R71J_REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
(cd "$R71J_REPO" && python3 -m pytest tests/test_r71j_long.py -q)
python3 "$R71J_REPO/campaigns/r7.1j-hs-s2-long/run_long.py" --list    # 3 points, 0 failed
```

4. The runs, from the login node (with the variables of step 2):

```bash
cd "$R71J_RUN" && sbatch --export=ALL,R71J_REPO=$R71J_REPO "$R71J_REPO/campaigns/r7.1j-hs-s2-long/long.sbatch"
```

   Output: `$R71J_RUN/long/<id>/d0/`, logs `$R71J_RUN/long_<job>_<index>.out`.
   A point whose folder holds a trajectory is refused. If only the S(q) or the
   loss failed, resubmit with `SCORE_ONLY=1` (see `long.sbatch`).

5. Download `$R71J_RUN` (all of `long/` and the logs).
