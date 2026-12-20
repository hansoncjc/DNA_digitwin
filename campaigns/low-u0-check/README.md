# Check simulations below U0 = 0.5

TIMELINE task 2.10 (author, 2026-12-19). Fixed points, no BO. Question: may the
lower limit `datasets.U0_MIN` = 0.5 (task 0a) go down for the next training,
where C_anchor 20 at 0 mM has U0 = 0.2 A, i.e. 0.17 at A = 0.85?

| index | id | U0 | r0 | n | m | U(0.5 r0) / kT | rmax/r0 |
|---|---|---|---|---|---|---|---|
| 0 | best_U0.17 | 0.17 | 2.247 | 13.60 | 7.21 | 2326 | 1.195 |
| 1 | soft_U0.17 | 0.17 | 2.421 | 6.81 | 4.96 | 31.7 | 1.447 |
| 2 | best_U0.35 | 0.35 | 2.247 | 13.60 | 7.21 | 4788 | 1.321 |
| 3 | soft_U0.35 | 0.35 | 2.421 | 6.81 | 4.96 | 65.3 | 1.673 |
| 4 | best_U0.5 | 0.50 | 2.247 | 13.60 | 7.21 | 6840 | 1.388 |
| 5 | soft_U0.5 | 0.50 | 2.421 | 6.81 | 4.96 | 93.3 | 1.798 |
| 6 | soft_U0.17_tail0.01 | 0.17 | 2.421 | 6.81 | 4.96 | 31.7 | 2.302 |
| 7 | ref0a (smoke test only) | 0.50 | 2 | 5.5 | 4 | 31.0 | 2.069 |

- best: R4.1a eval 34. soft: softest corner of the R4.1 box at 20 bp
  (k 0.90, a_m 2.91, delta 1.09).
- Pass (index 0-5): no pair below 0.5 r0 in any sample of the whole run, and no
  first peak in S(q) (rule of the measured targets: q 0.006-0.03, prominence
  0.45). Index 6 only shows the effect of the cutoff (tail cut 0.01 instead of
  0.1 kT).
- Forward model as R4.1: `run_simulation` and `convert_to_SAXS_fft` defaults
  (seed 42, 22,500,000 steps), N 5000, density 0.005. `simulation.py` is not
  changed: `run_low_u0.py` attaches a HOOMD callback that reads the positions
  every 100 steps (0.1 tau, 225,000 samples) and calls `count_close_pairs`.
  On a CPU run of 101,000 steps the trajectory and the energy log are
  bitwise the same with and without it.
- The six runs cover 20 bp only. They do not show that U0 = 0.17 is safe for
  every n and m: at n 5.5, m 4 the energy at 0.5 r0 would be 10.5 kT.
- One run per point: no error estimate.

## Result (2026-12-20, job 44406197, commit 24863ab)

All six runs pass: 0 of 225,000 samples below 0.5 r0 in each, no first peak.
Closest pair 0.721, 0.559, 0.751, 0.598, 0.769, 0.622 r0 (index 0-5); control
0.536 r0. The closest distances follow the Boltzmann estimate, so the limit in
`datasets.check_mapped_params` is now U0 >= 0.17 and U(0.5 r0) >= 31.0 kT
instead of U0 >= 0.5. The text above describes the state before the runs.

## Submission (commands for the author)

1. Locally: commit and push.

2. On klone, a pinned checkout (`LOWU0_REPO`) at this commit and a run folder
   (`LOWU0_RUN`). Check that no running job uses the checkout before pulling.

3. Check on a CPU node:

```bash
module load cuda/11.8
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export MC_DFM_ROOT=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM
export PYTHONPATH="$LOWU0_REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
(cd "$LOWU0_REPO" && python3 -m pytest tests/test_low_u0_check.py -q)
python3 "$LOWU0_REPO/campaigns/low-u0-check/run_low_u0.py" --list    # 8 points, 0 failed
```

4. Smoke test (200 tau), then read the `TIMING` and `RESULT` lines:

```bash
cd "$LOWU0_RUN" && sbatch --array=1,7 --time=00:40:00 --export=ALL,LOWU0_REPO=$LOWU0_REPO,LOWU0_OUT=smoke,LOWU0_STEPS=200000 "$LOWU0_REPO/campaigns/low-u0-check/low_u0.sbatch"
```

   `TIMING soft_U0.17 ... scaled to 22500000 steps` is the expected length of a
   full run; it must be well below the 10 h limit. `RESULT ref0a` should give a
   step-0 distance of 1.4515 and 0 entries, and a closest distance near 1.135
   (0a; GPU reruns are not guaranteed bitwise repeatable).

5. The seven runs:

```bash
cd "$LOWU0_RUN" && sbatch --export=ALL,LOWU0_REPO=$LOWU0_REPO "$LOWU0_REPO/campaigns/low-u0-check/low_u0.sbatch"
```

   Output: `$LOWU0_RUN/low_u0/<id>/`, logs `$LOWU0_RUN/low_u0_<job>_<index>.out`.

6. Download `$LOWU0_RUN` (all of `low_u0/`, `smoke/` and the logs).
