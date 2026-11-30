# Inverse-design targets

Generation scripts and settings for the target S(q) curves used by
`inverse.py` campaigns (filled by the target-regeneration task). Targets use
the forward model's saxs-fft settings (`N_grid = 600`, `trim = slice(6, -6)`);
`inverse.py` checks the `N_grid` and records each target's md5 at the first
start of a run.

## Targets (2026-10-12)

| Directory | Use | Structure | N | L_box (σ) | q1 (Å⁻¹) |
|---|---|---|---|---|---|
| `fcc_rho0.10_D45.7_pad2.2/` | R6.4 | FCC crystallite, ρ* = 0.10, D = 45.7 σ | 5017 | 100.54 | 0.01289 |
| `fcc_rho0.05_D57.6_pad1.738/` | R6.5 | FCC crystallite, ρ* = 0.05, D = 57.6 σ | 5017 | 100.11 | 0.01022 |
| `fluid_hs_rho0.763944_D23.21_pad4.309/` | R6.6 | Hard-sphere fluid droplets, φ = 0.4, 16 frames | 5000 | 100.0 | 0.02717 |
| `fluid_hs_rho0.095493_D46.42_pad2.154/` | R7.1g–i | Hard-sphere fluid droplets, φ = 0.4, σ_HS = 2σ, 16 frames (2026-11-29, klone; see below) | 5000 | 100.0 | 0.01364 |

FCC crystallites: spherical cut of a bulk lattice, i.i.d. Gaussian
displacements σ_disp = 0.10 σ, seed 0, one realization. The ρ* = 0.05
crystallite is the ρ* = 0.10 one scaled by (0.10/0.05)^(1/3) (same N and
displacement draws, σ_disp kept at 0.10 σ).

## HS fluid at σ_HS = 2 (R7.1g–i, TIMELINE 4.4)

`hs_fluid/` holds the scripts that made the R6.6 fluid (klone copy of
2026-09-16: `HS_fluid.py` md5 `86600955…`, `run_fluid_target.py` `e680f533…`,
`run_hs_fluid_target.sh` `5bfd68d3…`, taken from `~/Desktop/HS_fluid_core/` on
2026-11-29), with one argument added: the contact diameter σ_HS (default 1),
positional in `HS_fluid.py` (`HS_fluid.py PHI [SIGMA_HS]`: HOOMD v2's
`context.initialize()` parses `sys.argv` with optparse and stops on unknown
options) and `--sigma-hs` in `run_fluid_target.py` (no HOOMD there).
Rule (author, 2026-11-29): lengths × σ_HS, times and dt × σ_HS²
(`hs_fluid/hs_fluid_settings.py`): σ_HS = 2 keeps φ, φ_eff = 0.379 and every
step count. σ_HS = 1 gives the original settings (`tests/test_hs_fluid_target.py`),
and Stage 2 at σ_HS = 1 on the original Stage 1 trajectory
(`~/Desktop/HS_fluid_core/HS_N17576_phi0.4000.gsd`) writes droplets identical to
`fluid_hs_rho0.763944_D23.21_pad4.309/fluid_droplets.gsd` (positions, diameters,
types and box of all 16 frames; the file bytes differ by the gsd version, 4.2.0
against 3.3.2; checked 2026-11-29). The Brownian seed is the wall-clock
microsecond as before; it is printed and saved to `<traj>_seed.txt`.

On klone (author), from the main clone after `git pull`:

```bash
HS_REPO=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/DNA_digitwin
HS_RUN=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/inverse/04_fluid/target/HS_fluid_core_s2
mkdir -p "$HS_RUN" && cd "$HS_RUN"
git -C "$HS_REPO" status --short --untracked-files=no      # must print nothing
sbatch -p gpu-l40 --export=ALL,HS_REPO=$HS_REPO \
  "$HS_REPO/campaigns/inverse/inverse-targets/hs_fluid/run_hs_fluid_target.sh" 0.400 2
```

The job (gpu-l40 by `-p`; the script's default stays gpu-a40; 2 h limit; the σ_HS = 1 job 40218830 took 16 min on an A40 for the same
11 600 001 steps) writes `HS_N17576_phi0.4000_sHS2.000.gsd`, its `_seed.txt`
and `hs/rho0.095493/D46.42/pad2.154/fluid_droplets.gsd` (its own
`target_sq.npy` uses trim (3, −3) and is not the target). Log lines to check:
`sigma_HS = 2, phi = 0.4, dt = 0.0004, t_rand/t_eq/t_samp = 40/1200/3400,
steps 100000/3000000/8500000, image period 531250, seed …`; `phi = 0.40000,
rho* = 0.095493`; `D = 46.4159 sigma (realized …)`; `wrote 16 droplets`.

Then the target S(q), as for the R6 targets but on a gpu-l40 node (planned as
the node type of the R7.1g–i GPU jobs; those then moved to ckpt-all, whose
nodes are of several kinds, as ckpt-g2 for R6.5)
(`salloc -A zeelab -p gpu-l40 -G 1 -c 20 --mem 20G -t 1:00:00`):

```bash
module load cuda/11.8.0
source /gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate
SAXSFFT_ROOT=/gscratch/zeelab/hanson/codes/DNA_lipid_silica/saxs-fft
git -C "$SAXSFFT_ROOT" log -1 --format=%H      # the R6 targets used 53aa855abdc11e58b5dcbfbdf12f353ad1e87cab
export PYTHONPATH="$SAXSFFT_ROOT:${PYTHONPATH:-}"
T=fluid_hs_rho0.095493_D46.42_pad2.154
mkdir -p "$HS_RUN/in/$T"
cp "$HS_RUN/hs/rho0.095493/D46.42/pad2.154/fluid_droplets.gsd" "$HS_RUN/in/$T/"
TS=$HS_REPO/campaigns/inverse/inverse-targets
python -u "$TS/cpu_targets.py" "$HS_RUN/in" "$HS_RUN/out_cpu"
python -u "$TS/a40_targets.py" "$HS_RUN/in" "$HS_RUN/out_gpu" --require-gpu L40
```

Done 2026-11-29: job 43628945 (g3116, L40, 9 min 57 s, seed 23702), S(q) on g3090;
checks and provenance in `fluid_hs_rho0.095493_D46.42_pad2.154/meta.json`.

Download `$HS_RUN` without the 17576-particle trajectory if size matters
(keep `in/`, `out_cpu/`, `out_gpu/`, the job log, `*_seed.txt`). Locally the
directory gets `fluid_droplets.gsd`, `cpu/`, `gpu/` and `meta.json` (format as
the R6 targets plus σ_HS, dt, times, seed and job id), as the other targets.

## Layout

```
<target>/
  fcc_crystallite.gsd | fluid_droplets.gsd   configuration
  meta.json                                  parameters, md5s, both S(q), checks
  gpu/target_sq.npy, gpu/a40_info.json       S(q) on GPU (A40), a40_targets.py
  cpu/target_sq.npy, cpu/cpu_info.json       S(q) on CPU (Xeon Gold 6230R), cpu_targets.py
```

`target_sq.npy` has columns q (Å⁻¹) and S. Both scripts use saxs-fft 0.3.1
(`53aa855`) with the same settings and differ only in the device.

## Which file to use

Use the S(q) computed on the same kind of device as the simulated S(q).
The GPU and CPU versions of one configuration differ in how q-grid points lying
exactly on a shell boundary are assigned, which changes a few bins:

| Target | `shift_rmse`(cpu, gpu) |
|---|---|
| FCC ρ* = 0.10 | 7.7e-4 |
| FCC ρ* = 0.05 | 1.3e-2 |
| HS fluid | 4.1e-4 |
| HS fluid σ_HS = 2 (CPU: AMD EPYC 9534 on the gpu-l40 node g3090; GPU: L40) | 1.1e-4 |

GPU repeats on A40 and L40 agree to ~1e-14. CPU results also depend on the CPU
model: another cluster node gave `shift_rmse` 1.7e-3 against this CPU version
for FCC ρ* = 0.10.
