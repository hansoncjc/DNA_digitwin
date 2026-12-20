# R4.1a / R4.1b / R4.1c: physics-based mapping trained on the measured targets

R4.1a and R4.1b (TIMELINE 2.3) are finished; R4.1c (TIMELINE 2.11) is the rerun on 19 targets,
last section.

## R4.1a and R4.1b (as written before the runs)

TIMELINE task 2.3 (advisor 2026-12-02: train on all measured data, keep low q;
author 2026-12-06). The R4 rerun (`../r4-measured/`, six curves, old
extraction) on the targets of TIMELINE 2.6:
`Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/targets/`, read
with `measured_scattering_processing.load_config(targets_config.json)`. The
loss settings and the comparison window are the JSON's (`shift_rmse`,
`intensity_scale` none, `peak_search_range` (0.006, 0.03), `peak_prominence`
0.45, `dispersed_shift` 0.5, `compare_q_range` (0, 0.10): low q kept).

Why two campaigns: U0 = A (C_anchor/100)(1 + K_s C_NaCl). In the R3.2 box
(A 0.85–2.5) C_anchor 20 at 0 mM maps below U0 = 0.5 over the whole box and
C_anchor 20 at 10 mM over 53 % of it; `check_mapped_params` then fails every
evaluation. The author chose (2026-12-06):

| | R4.1a | R4.1b |
|---|---|---|
| targets | 16: without C_anchor 20 (d2–d17) | all 18 (d0–d17) |
| A box, init | [0.85, 5.0], 2.0 | [2.5, 5.0], 3.0 |
| mapped U0 (kT) | 0.51–35 | 0.50–35 |
| k, K_s, a_m, delta | R3.2 box and init | R3.2 box and init |
| loss, window | the JSON's, (0, 0.10) | the same |
| BO | one point per evaluation, 100 successful, seed 0 | the same |
| GPU jobs | `gpu-a40`, 3 h, 10G, max_wait 6 h | `ckpt-g2`, 3 h, 10G, max_wait 8 h |
| master | `cpu-g2`, 80 h | `cpu-g2`, 80 h |
| run directory (klone) | `.../Experiment_Data/08_R4.1a_Huat_16/` | `.../Experiment_Data/09_R4.1b_Huat_18/` |

- The whole box of each campaign maps every one of its targets inside the
  limits (startup checks, `tests/test_r41_measured.py`).
- Dataset id = `d<index in the JSON target list>`: d0 C20/0 mM, d1 C20/10,
  d2–d6 C60/0–40, d7 C100/0, d8 C100/10 (L 20), d9 L 40, d10 L 80,
  d11–d13 C100/20–40, d14–d17 C140/10–40. The same target has the same id in
  both campaigns. Measured q1 0.0106–0.0141; d0, d2, d7 (0 mM) are dispersed.
- Forward model as R3.2 (N 5000, density 0.005, saxs-fft, seed 42).
- The window comparison (0 against 0.006) waits until these two are done.
- One run per campaign: no error estimate.
- Not measured: GPU job time at U0 up to 35 (R4, U0 up to 12.5 on gpu-a40:
  median 28 min, at most 43 min); ckpt-g2 queueing and preemption (a
  preempted job is resubmitted up to `max_job_retries` 2 times, then the
  evaluation fails and BO continues).
- Estimate: about 750 GPU h (a) and 840 GPU h (b); 55–80 h each if all jobs of
  an evaluation start together. A master may need one resume at 80 h.

### Submission (commands for the author)

1. Locally: commit and push.

2. On klone, the working clone and the pinned copy (the copy does not exist
   yet; it stays at the R4.1 commit while the campaigns run):

```bash
WORK=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin
R41_REPO=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin_r41
EXP=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/digitwin_test/Experiment_Data
git -C "$WORK" pull --ff-only
git clone "$WORK" "$R41_REPO"
git -C "$R41_REPO" log -1 --oneline        # must be the R4.1 commit
mkdir -p "$EXP/08_R4.1a_Huat_16" "$EXP/09_R4.1b_Huat_18"
```

3. Tests on a CPU node (`salloc -A zeelab -p cpu-g2 -c 2 --mem 8G -t 1:00:00`;
   set `R41_REPO` again in the new shell):

```bash
module load cuda/11.8
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export MC_DFM_ROOT=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM
export PYTHONPATH="$R41_REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
(cd "$R41_REPO" && python3 -m pytest tests/test_r41_measured.py tests/test_r4_measured.py -q)
```

4. Startup checks and a smoke test per campaign, each in its own directory
   (from the login node, with the variables of step 2):

```bash
S=$R41_REPO/campaigns/r4.1-measured-all/run_r41.sbatch
cd "$EXP/08_R4.1a_Huat_16"
sbatch -J r41a_check --time=00:30:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=a,R41_ARGS="--check-only" "$S"
sbatch -J r41a_smoke --time=04:00:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=a,R41_ARGS="--smoke --steps 200000",R41_OUT=out_smoke "$S"
cd "$EXP/09_R4.1b_Huat_18"
sbatch -J r41b_check --time=00:30:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=b,R41_ARGS="--check-only" "$S"
sbatch -J r41b_smoke --time=04:00:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=b,R41_ARGS="--smoke --steps 200000",R41_OUT=out_smoke "$S"
```

   Check `Optimization_Results/r41_startup_checks.json` (`problems` empty) and
   that each smoke wrote two evaluations to `out_smoke/bo_trajectory.csv`.

5. The campaigns, after the checks (one master per directory):

```bash
cd "$EXP/08_R4.1a_Huat_16" && sbatch -J r41a_master --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=a "$S"
cd "$EXP/09_R4.1b_Huat_18" && sbatch -J r41b_master --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=b "$S"
```

   Resume after a walltime or a stop: the same command from the same
   directory, once the old master has ended (`squeue -u "$USER"`).

## R4.1c

The limits of the mapped parameters are now U0 >= 0.17 and U(0.5 r0) >= 31 kT (TIMELINE 2.10), so
C_anchor 20 at 0 mM no longer forces A >= 2.5, and C_anchor 140 at 0 mM is usable (TIMELINE 2.8).
Settings (author, 2026-12-19 and 2026-12-20):

| | R4.1c | R4.1a |
|---|---|---|
| targets | 19: d0-d17 and d18 = C140/0 mM | 16 (d2-d17) |
| A box, init | [0.85, 2.5], 2.0 | [0.85, 5.0], 2.0 |
| a_m box, init | [2.91, 6.0], 3.2727 | [2.91, 4.0], 3.2727 |
| k, K_s, delta; loss, window, forward model, BO | as R4.1a, started fresh | |
| GPU jobs, master | as R4.1a (`gpu-a40`, 3 h, 10G; `cpu-g2`, 80 h) | |
| run directory (klone) | `.../Experiment_Data/10_R4.1c_Huat_19/` | `.../08_R4.1a_Huat_16/` |

- a and b keep their 16 and 18 targets: both leave out C140/0 by name, and
  `tests/test_r41_measured.py` holds the names and md5 they ran with.
- Not targets: C20 at 20, 30, 40 mM (reason in `targets_config.json`).
- Mapped range over the box: U0 0.17-17.5, n up to 25.8. R4.1a/b ran n up to 20.7, so the stiffest
  corner (n 25.8, m 15.5, U0 17.5, r0 1.63) is run first at full length (`stiff_check.py`).
  The softest one is `soft_U0.17` of `../low-u0-check/` (passed, TIMELINE 2.10).
- Flat S = 1 on the 19 targets: 11.762 (10.929 on the 18, 0.833 on d18).
- Estimate: 1150-1200 GPU h (R4.1a: 0.62 h per job at A <= 2.5; n 15-22 no slower; n up to 26 not
  measured before the stiffness check). About 90 h if the jobs of an evaluation start together
  (R4.1a: 0.87-0.93 h per evaluation), so one resume of the 80 h master.

### Submission (commands for the author)

1. Locally: commit and push.

2. On klone (login node), a new pinned copy; `DNA_digitwin_r41` stays at the commit of a and b:

```bash
WORK=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin
R41_REPO=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin_r41c
RUN=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/digitwin_test/Experiment_Data/10_R4.1c_Huat_19
S=$R41_REPO/campaigns/r4.1-measured-all/run_r41.sbatch
git -C "$WORK" pull --ff-only
git clone "$WORK" "$R41_REPO"
git -C "$R41_REPO" log -1 --oneline        # must be the R4.1c commit
mkdir -p "$RUN" && cd "$RUN"
```

3. Startup checks, pipeline smoke test and stiffness check (they can run at the same time):

```bash
sbatch -J r41c_check --time=01:00:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=c,R41_ARGS="--check-only" "$S"
sbatch -J r41c_smoke --time=04:00:00 --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=c,R41_ARGS="--smoke --steps 200000",R41_OUT=out_smoke "$S"
sbatch --export=ALL,R41_REPO=$R41_REPO "$R41_REPO/campaigns/r4.1-measured-all/stiff_check.sbatch"
```

   - `Optimization_Results/r41_startup_checks.json`: `problems` empty, 19 targets, dispersed only
     d0, d2, d7.
   - `out_smoke/bo_trajectory.csv`: two evaluations, each with d0 and d18.
   - `stiff_check/stiffest/stiff_result.json`: `passed` true. Every frame complete, log finite,
     temperature 1.00 +- 0.01 in each quarter, no pair below 0.5 r0. If it fails, do not submit:
     the upper bound of a_m has to come down.

4. The campaign, only after all three passed (one master per directory):

```bash
cd "$RUN" && sbatch -J r41c_master --export=ALL,R41_REPO=$R41_REPO,R41_CAMPAIGN=c "$S"
```

   Other GPU partition: add `R41_GPU_PARTITION=ckpt-all` to `--export`. Resume after a walltime or
   a stop: the same command from the same directory, once the old master has ended.
