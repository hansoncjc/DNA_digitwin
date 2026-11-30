# R7.1i one-step inverse design (physics-based endpoint), HS fluid rescaled to σ_HS = 2, λ_old = 2

TIMELINE task 4.4 (advisor meeting 2026-11-26; author 2026-11-29). The R6.6 HS
fluid target needs r0 ≈ 1.16, out of the eval-56 mapping's reach (r0 ≥ 1.894;
R7.1d–f). The target is regenerated on klone at the same φ = 0.4 with contact
diameter σ_HS = 2σ (s = 2): `../inverse-targets/hs_fluid/` with σ_HS = 2
(lengths × s, times and dt × s²), S(q) by `cpu_targets.py` and `a40_targets.py`
as the R6 targets.

The rescaled HS set (author, 2026-11-29): R7.1g (λ_old 1), R7.1h (0), R7.1i (2),
the counterparts of R7.1d, R7.1e, R7.1f. Rule: R7.1f's config
(`../r7.1f-onestep-hs-lam2/config.py`) with only the target and the GPU job settings (R6.5's, on `ckpt-all`) changed; description and
out_root follow the name. Settings and sources: `config.py` docstring. The
two-step route is not rerun on this target (author, 2026-11-29).

Reach: the spacing needs r0 ≈ 1.160 × 2 = 2.32 (R6.9), L_bridge ≈ 52 bp,
inside the box (5–183.15 bp) and the R3.2 training range (20–80 bp).

λ in these campaign files is the code's `lambda_shift` (λ_old). The paper
writes the loss as λ·spacing + (1 − λ)·M4 and converts once,
λ = λ_old/(1 + λ_old): λ_old 2 here is λ = 2/3 in the paper (TIMELINE 6.10).

| Setting | Value |
|---|---|
| Target | `inverse-targets/fluid_hs_rho0.095493_D46.42_pad2.154/cpu/target_sq.npy` (φ = 0.4, σ_HS = 2, N 5000, L_box 100σ), md5 `ef0cc1e8ae199ea987ea75f112426f9f`, q1 0.013641 Å⁻¹ (R6.6: 0.027176); `meta.json` there |
| Loss | `shift_rmse`, `metric_kwargs` `{"lambda_shift": 2.0}` (as R7.1f) |
| Box | as R7.1d: `mapping.physics_condition_box` on the R6.6 ranges r0 [1, 3.5], U0 [0.5, 8], salt 0–40 mM, L_bridge ≥ 5 bp: L_bridge 5–183.15 bp (r0 1.894–3.5), C_anchor 41.57–170.52, C_NaCl 0–40 mM |
| Initial point | (80 bp, 100, 20 mM), as R7.1 |
| BO | batch 10, `max_evals` 100, `bo_seed` 0; simulation seed 42 |
| GPU jobs | `ckpt-all` with R6.5's other settings (author, 2026-11-30: the first submission on `ckpt-g2`, masters 43630145–47, stayed pending overnight and was cancelled; gpu-l40 has only 4 GPUs; R7.1d–f ran on `gpu-a40` 4 h): 5 h, 10G, `max_job_retries` 2, `max_wait` 8 h. ckpt-all nodes are of several kinds; the target CPU S(q) is from a gpu-l40 node (AMD EPYC 9534) |
| Master | `inverse_parallel.sbatch`: `cpu-g2`, 80 h, `--signal=B:TERM@120` |
| out_root | `/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/inverse/r7/r7.1i-onestep-hs-s2-lam2/Optimization_Results` |
| Pinned copy | `DNA_digitwin_r7ghi`, one copy shared by R7.1g, R7.1h and R7.1i (author, 2026-11-29; C33 asks one per campaign; the three run one commit) |

## The target

Generated on klone 2026-11-29 (Stage 1+2 job 43628945 on gpu-l40, S(q) on the
gpu-l40 node g3090; steps in `../inverse-targets/README.md`, "HS fluid at
σ_HS = 2"); provenance and checks in its `meta.json`.

## Submission (commands for the author)

The steps are those of `../r7.1-onestep-fcc0.05/README.md`, with these names.

1. Locally: commit and push (C37: before the copy is made). On klone: `git pull`
   in the main clone, `git status` clean, `git log -1`.

2. Pinned copy and run folder:

```bash
R7_MAIN=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin
R7_REPO=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin_r7ghi
R7_RUN=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/inverse/r7/r7.1i-onestep-hs-s2-lam2
R7_CFG=$R7_REPO/campaigns/inverse/r7.1i-onestep-hs-s2-lam2/config.py
test ! -e "$R7_REPO" && cp -a "$R7_MAIN" "$R7_REPO"
git -C "$R7_REPO" status --short --untracked-files=no   # must print nothing
git -C "$R7_REPO" log -1 --oneline   # must be the commit with the σ_HS = 2 target S(q)
ls "$R7_CFG"                        # must exist
mkdir -p "$R7_RUN"
```

3. Tests and startup check on a CPU node
   (`salloc -A zeelab -p cpu-g2 -c 2 --mem 8G -t 1:00:00`; in the new shell set
   `R7_REPO`, `R7_CFG` again):

```bash
module load cuda/11.8
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
export MC_DFM_ROOT=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM
export PYTHONPATH="$R7_REPO:$MC_DFM_ROOT:${PYTHONPATH:-}"
(cd "$R7_REPO" && python3 -m pytest tests -q)
python3 "$R7_REPO/inverse.py" "$R7_CFG" --check
```

   Expected lines (local check 2026-11-29, hoomd and Scattering_Simulator stubbed):

```
[bo] N_grid check d0: target ~600, simulation 600
[inverse]   md5 ef0cc1e8ae199ea987ea75f112426f9f; 508 points, q 0.0016602-0.13116; first peak q1=0.013641 (S=1.78, 1 peak(s)); self-loss 0
[inverse] rmax < L/2 on 343 grid points; worst rmax=10.767 (L/2=50.000) at {'L_bridge': 183.15..., 'C_anchor': 170.51..., 'C_NaCl': 40.0}
[inverse]   sha256 14ba39b6d4cea0f0c13fc6c2854a8120caaf5f4daca091bd38df170bb62b2d95; physics; ...
[inverse] commit <hash>          # no "(tracked files modified)"
[inverse] parallel (one GPU job per evaluation); max_evals=100 ...; batch_size=10; bo_seed=0
[inverse] --check passed; resume state: {... 'next_eval_id': 0}
```

4. Smoke test: optional. The run path is R7.1d's; only the target file differs.
   If wanted, as R7.1 step 4 with `-J inv_r7i_smoke` and
   `--out $R7_RUN/smoke --steps 2000000`.

5. The run:

```bash
sbatch -J inv_r7i -o "$R7_RUN/master_%j.out" -e "$R7_RUN/master_%j.out" \
  --export=ALL,INV_REPO=$R7_REPO,INV_CONFIG=$R7_CFG \
  "$R7_REPO/campaigns/inverse/inverse-example/inverse_parallel.sbatch"
```

   Stop by hand: `scancel --batch --signal=TERM <master id>`. Resubmitting the
   same command resumes.

   After the first start, check the loss weight:
   `grep '"lambda_shift"' "$R7_RUN/Optimization_Results/inverse_config.json"` must show 2.0.

## What to watch

As R7.1 (README there): the `--check` lines at the top of the master log,
`[bo] <batch>: k/10 successful; N/100 in total` after each batch,
`loss_components.txt` growing by 10 rows per batch, and `inverse_summary.txt`
with `conditions: ...` at the end. R7.1d–f took 11–12 h each for 100
evaluations on `gpu-a40` (2026-11-24/25); R6.5 (FCC, same batch size) took
14.3 h on `ckpt-g2`.
