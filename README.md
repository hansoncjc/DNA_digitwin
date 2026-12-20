# DNA_digitwin

Digital-twin training framework for DNA-mediated silica nanoparticle (siNP) assemblies.

The package wraps a coarse-grained HOOMD-blue simulator, a SAXS / S(q)
extraction pipeline, and a BoTorch Bayesian-optimization (BO) loop, and
ties them together with a small `Dataset` abstraction that carries
**experimental conditions** + **mapping equations** from experimental
inputs to simulation parameters. The BO loop can be told to either:

- **`mode="map"`** – optimize the coefficients of the physics-based
  mapping (`k`, `A`, `K_s`, `a_m`, `delta`) that translate experimental
  inputs (`L_bridge`, `C_anchor`, `C_NaCl`) into simulation inputs
  (`r0`, `U0`, `n`, `m`), shared across many experimental conditions;
  `density` is fixed per dataset, or
- **`mode="sim"`** – optimize the simulation inputs themselves
  (`density`, `r0`, `U0`, `n`, `m`) directly, either globally or
  per-dataset.

Per-dataset evaluations can be run **sequentially** in one Python
process or **in parallel** by submitting one Slurm GPU job per dataset
per BO iteration.

---

## Repository layout

```
DNA_digitwin/
├── bo.py                 # ParamSpace, make_global_objective, run_bo
├── datasets.py           # ExperimentalParams, SimulationParams, Dataset
├── simulation.py         # run_simulation (HOOMD), mie_r0
├── scattering.py         # GSD → I(q)/S(q): convert_to_SAXS, convert_to_SAXS_fft, extract_exp_sq
├── metrics.py            # compare_saxs_curves, compare_to_exp[_saxsfft] (MSE / weighted APDist + plots)
├── measured_scattering_processing.py  # measured S(q) -> BO targets, settings from a JSON next to the data
├── inverse.py            # inverse design driver: one config module per campaign
├── mapping.py            # mapping files: save / load a trained mapping (one JSON file)
├── campaigns/
│   ├── r3.1-gt/          # R3.1: virtual ground truth (conditions, coefficients, generation, QC); mapping/ground_truth.json
│   ├── r3.2-physics-validate/  # R3.2: BO training of the physics-based mapping on it; mapping/r3.2_eval056.json
│   ├── r4-measured/      # R4: physics-based mapping trained on six measured SAXS curves (data/ in the repo)
│   ├── r4.1-measured-all/  # R4.1a/b/c: the same on 16 / 18 / 19 measured targets of Sq_measured/targets/ (TIMELINE 2.3, 2.11)
│   ├── r5.1-predict/     # R5.1: S(q) predicted with the R3.2 eval-56 coefficients at new conditions
│   └── inverse/
│       ├── inverse-example/  # inverse.py example config (smoke tests), sbatch templates
│       ├── inverse-targets/  # target S(q) generation for inverse campaigns
│       ├── r6.*/, r7.1*-onestep-*/   # one config per campaign (R7.1, R7.1b-i: one-step, BO over conditions)
│       └── analysis/         # pack_run.py (cluster: run summary + tar), structure_metrics.py (local: S(q) loss, q1, PTM, g(r))
├── parallel/             # Slurm launcher: submits 1 GPU job per dataset per BO iteration
│   ├── __init__.py
│   ├── submit_parallel.py
│   └── worker.py
├── formfactors/
│   └── sasmodels_sphere_fit.txt   # polydisperse sphere form factor for I(q)→S(q)
├── LICENSE
└── README.md
```

---

## External dependencies

The framework is a thin layer on top of several libraries. Install /
make importable on `PYTHONPATH` before training:

- `hoomd` (v2.x API – uses `hoomd.context`, `hoomd.md.pair.table`,
  `hoomd.dump.gsd`, `hoomd.analyze.log`)
- `torch`, `botorch`, `gpytorch` – Gaussian-process surrogate +
  `qLogExpectedImprovement` acquisition
- `numpy`, `scipy`, `pandas`, `matplotlib`, `gsd`
- `apdist` – optional, only needed if you choose `metric="apdist"`
- `sasmodels`, `bumps` – optional, only needed to regenerate the measured
  S(q) in `Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/`
- [**MC-DFM**](../MC-DFM) – `Scattering_Simulator.pairwise_method` for
  the GSD → I(q) path used by `convert_to_SAXS` (`scattering_method="mcdfm"`)
- [**saxsfft**](https://github.com/your/saxsfft) – `StructureFactor`
  used by `convert_to_SAXS_fft` (`scattering_method="saxsfft"`),
  recommended when an experimental S(q) is already available

Both `MC-DFM` and the `DNA_digitwin` repo root must be on
`sys.path` / `PYTHONPATH` before importing `bo`.

---

## Core concepts

### `ExperimentalParams` (`datasets.py`)
Flat container for everything that comes from the experiment: stock
chemistry (`C_stock`, `V_stock`, `V_total`, `rho_si`), solution
composition (`C_NaCl`, `C_anchor`, `b_bridge`), DNA sequence lengths
(`L_poly`, `L_bridge`, `L_HBP`), and geometry (`d_si`, `t_b`).
`C_bridge = b_bridge * C_anchor` is exposed as a property.

### `SimulationParams` (`datasets.py`)
What the simulator actually consumes: `density`, `n`, `m`, `U0`, `r0`,
`N`, `steps`, `dt`, `kT`. Any of these can be left `None` and filled in
by the mapping equations.

### `Dataset` (`datasets.py`)
Bundles one `(experimental, simulation, exp_path, weight, out_dir, datatype)`
record and exposes the **mapping equations** that connect them.

`physics_params(k, A, K_s, a_m, delta)` (module function `physics_map`,
task 0c-1, 2026-10-09) is the mapping `mode="map"` uses:

- `r0/σ = 1 + k · (l + 0.34 · L_bridge) / d_si`, with `l = 32.04` nm the
  length of every linker part except the bridge (two bilayers, two ssDNA
  spacers, two hybridized ends of the Chiang et al. 2025 construct) and
  `0.34` nm/bp the dsDNA contour length; `L_bridge` in bp. Same `r0` as
  `r0_sigma` at its defaults.
- `g = r0 / (r0 − 1)` (particle size over shell thickness);
  `m = a_m · g`, `n = (a_m + delta) · g`.
- `U0 = A · (C_anchor / 100) · (1 + K_s · C_NaCl)`.
- `check_mapped_params` rejects `U0 < 0.17`, `n < 5.5`, `m < 4`,
  `n − m < 1` and `U(0.5 r0) < 31.0` kT; such an evaluation fails. The
  energy limit keeps pairs out of the zero-force core of the table: it is
  that of the softest potential checked in task 0a (`U0 = 0.5`, `n = 5.5`,
  `m = 4`). `U0 = 0.17` is the lowest value simulated
  (`campaigns/low-u0-check/`, TIMELINE 2.10). Until 2026-12-20 the limit was
  `U0 ≥ 0.5`; every point inside the old limits is inside the new ones.

The older mapping functions below are kept but not used by `bo.py`:

- `rho_N(alpha)` → number density, with theoretical base
  `(6/π) · (C_stock / (ρ_Si·1000)) · (V_stock / V_total)` scaled by
  the global `alpha`.
- `r0_sigma(k, LC_ss=0.63, LC_ds=0.34)` → `r0` in units of σ:
  `r0/σ = 1 + k · ( 2(t_b + LC_ss·L_poly) + LC_ds·(2·L_HBP + L_bridge) ) / d_si`
- `U0_from_gaussian(A, mu_c, sigma_c, K_s)` → **1D** Gaussian in
  `C_anchor` multiplied by a **monotonic linear salt prefactor**.
  `K_s` is the salt-response slope `k_s` (units 1/mM, default `0.05`);
  salt and anchoring DNA coverage are decoupled. The former `b_bridge` Gaussian
  term has been removed (always ≡ 1 under fixed `b_bridge = 0.5`):
  - `S = 1 + K_s · C_NaCl`  
    (`C_NaCl = 0` gives `S = 1`, i.e. full anchor-driven well;
    more salt only raises `U0`, never collapses it → no re-entrant
    high-salt dispersion.)
  - `U0 = A · S · exp( -(C_anchor - mu_c)²/(2σ_c²) )`

  *(Superseded: an earlier form fed a salt-modulated `C_anchor_eff =
  (1 + sat)·C_anchor` into a 2D Gaussian in `(C_anchor_eff, b_bridge)`,
  which caused unphysical high-salt re-dispersion. See
  `Salt_Concentration.md` §3 for history.)*

### `datatype` — S(q) vs I(q) input switch
The `datatype` argument on `Dataset` (and the matching key in
`Dataset.from_dict`) tells the objective how to interpret the file at
`exp_path`:

- `datatype="sq"` (default) — the file is already a structure factor
  `[q, S(q)]`. It is loaded as-is by `Dataset.load_exp_curve` and fed
  straight into the comparison metric. `ffpath` is unused on the
  experimental side.
- `datatype="iq"` — the file is an experimental scattering intensity
  `[q, I(q)]`. The objective converts it to an effective S(q) on the
  fly via `scattering.extract_exp_sq(...)`, which divides out the
  polydisperse sphere form factor stored at `ffpath` (default:
  `formfactors/sasmodels_sphere_fit.txt`) over the q-window
  `[q_min=0.02, q_max=0.03]` Å⁻¹.

Pick `"sq"` when you have already pre-processed your experimental
SAXS into a structure factor (e.g. via `saxs-fft` or an external
fitting tool); pick `"iq"` when you want the framework to handle the
form-factor division itself. The simulated side always produces an
S(q), so the choice only affects how the experimental curve is read.

Measured S(q) of the 22 bridged Huat room-temperature curves (sasmodels
polydisperse sphere fitted to the silica + DOPC SAXS curve, c and B fitted
per curve in q 0.033–0.12 Å⁻¹) are in
`Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/`, as
`[q, S, sigma_S]` for `datatype="sq"`. Read its `README.md` before use: keep
the loss q range below about 0.10 Å⁻¹, and `chol_140_nacl_00_bridge_20` is
flagged. BO targets made from them, with their loss settings, are in its
`targets/` and `targets_config.json`.

Use `trim_tail=N` on `make_global_objective` to drop the last `N`
points of the loaded experimental curve before comparison. The default
is `0`, which is what every S(q) target (ground truth, inverse-design
targets) needs; pass e.g. `200` only for a measured I(q) with a noisy tail.

### Curve metrics (`metrics.py`)

Three loss modes are supported via `metric=` on `make_global_objective`:

- **`mse`** – mean squared error on log10 intensities (default).
- **`apdist`** – weighted Amplitude–Phase Distance on log10 intensities
  over a normalized parameter domain `[0, 1]`:

  ```
  loss = dp_coeff * dp + (1 - dp_coeff) * da
  ```

  Default `dp_coeff=0.5`. Set `dp_coeff=0.0` for amplitude-only loss
  (`da`); set `dp_coeff=1.0` for phase-only loss (`dp`).

  **Note:** this weighted form differs numerically from the earlier
  unweighted `da + dp` sum; do not compare loss values across versions.

When `metric="apdist"`, phase-warp diagnostic plots are saved by default
(`plot_apdist=True`) under `eval_XXX/<dataset_id>/apdist_plots/`:

- `compare_apdist_warped.png` – log10 overlay after phase warp
- `compare_apdist_warp_detail.png` – warp detail panel

The standard overlay `compare_to_exp_saxsfft.png` is still written in
the eval directory. Pass `plot_apdist=False` to skip the warp plots.
When `metric="mse"`, `dp_coeff` and `plot_apdist` are ignored (a warning
is emitted if non-default values are supplied).

- **`shift_rmse`** (saxs-fft only) – peak-aligned log10 RMSE plus a
  first-peak spacing term:

  ```
  loss = M4 + lambda_shift * |ln(q1_sim / q1_tgt)|
  ```

  Each curve's q axis is divided by its own first peak `q1`; the
  simulated intensity is scaled by the high-q `S(q) → 1` band; M4 is the
  RMS log10 difference on a 512-point log grid. With
  `compare_q_range=None` the window is the overlap of the two curves on
  `x = q/q1`, minus `overlap_trim` points per end (default 0; the saxs-fft
  trim already drops 6 bins per end). All parameters go in
  `metric_kwargs` (see `metrics.shift_rmse_params`); the defaults are the
  task-0b choice (2026-10-08): peak search (0.006, 0.12) Å⁻¹, prominence
  `0.3 × (max − min)` of the smoothed curve in that window, asymptote band
  (0.085, 0.100) Å⁻¹, `no_peak="fail"`, both asymptote rules `"fail"`.

  A curve whose smoothed S stays below `1 + dispersed_delta` in the search
  window is dispersed: neither curve is aligned (both use
  `x = q/q1_tgt`) and the spacing term is `dispersed_shift` (0 when both
  curves are dispersed). `dispersed_delta=0.5` sits in the gap between
  flat curves (`s_max − 1 ≤ 0.089`) and curves with a peak (`≥ 0.746`) on
  the saved inverse-run curves; `dispersed_shift=0` avoids a step in the
  loss at the dispersed boundary (mapping ground truth contains
  dispersed conditions).

  `peak_prominence` (default `None`, measured targets only) replaces this
  rule: a first peak is a `find_peaks` peak of the smoothed curve with
  prominence at least `peak_prominence` (absolute, in S units), the lowest-q
  one is taken, and a curve with none in the search window is dispersed;
  `dispersed_delta`, `prominence_frac` and `no_peak` are then unused. A
  low-q rise or a taller second peak group does not change a peak's
  prominence. With `None` the rule above is unchanged.

  `intensity_scale="none"` (default `"asymptote"`) skips the asymptote
  scaling and compares the simulated curve at its own intensity; the
  asymptote parameters are then unused. R4 uses it because the measured
  S(q) does not level off at 1 in the band
  (`campaigns/r4-measured/r4_config.py`).

  The diagnostics key `loss` is the total `M4 + shift_term` (it was `mse`
  before 2026-10-08, when the metric was named `shift_mse`).

  Every eval writes `shift_rmse_diagnostics.json` with the parameters,
  both peaks, and which fallbacks fired. A `metrics.MetricFailed` fails
  the evaluation (logged as `METRIC_FAILED`, not given to the GP); in the
  parallel path the worker writes a `METRIC_FAILED` flag and the job is
  not resubmitted, since the simulation itself succeeded.

### `ParamSpace` (`bo.py`)
Declarative description of the BO search vector: one entry per
parameter, each value shared by all datasets. Each entry takes `bounds`
(lo < hi) and an optional `init`, or `"fixed": value` to bypass
optimization while still feeding the value into the mappings/sim; any
other key raises. Which names are allowed depends on `mode`. The vector
is optimized in `[0, 1]^D` and mapped back to physical bounds internally.

```python
param_cfg = {   # mode="map": exactly the five mapping coefficients
    "k":     {"bounds": (0.4, 0.9),  "init": 0.76},
    "A":     {"bounds": (0.85, 2.5), "init": 2.0},
    "K_s":   {"bounds": (0.0, 0.10), "init": 0.05},
    "a_m":   {"bounds": (2.91, 4.0), "init": 3.27},
    "delta": {"bounds": (1.09, 4.0), "init": 3.27, "fixed": 3.2},  # "fixed" freezes one
}
```

### `make_global_objective(...)` (`bo.py`)
Builds a callable `objective(x_unit, ffpath)` that, for one BO query:
1. Decodes the unit vector into the global parameters.
2. For every `Dataset`, resolves `(density, r0, U0, n, m)` according
   to `mode`:
   - `"map"`: `dataset.physics_params(k, A, K_s, a_m, delta)` gives
     `r0, U0, n, m`; `density` is `dataset.sim.density` (the former
     `alpha` coefficient was removed). The ParamSpace must hold exactly
     these five global coefficients; `bo_trajectory.csv` and
     `sim_params_*.csv` carry one column per coefficient, which
     `load_warm_start_from_trajectory` reads back on resume.
   - `"sim"`: takes `density, r0, U0, n, m` directly from the param space,
     falling back to `dataset.sim.*`. `m_rel` may replace `m`:
     `m = 4 + m_rel (n - 5)`, so `m_rel` in `[0, 1]` keeps `m` in
     `[4, n - 1]` while `n` moves. It needs `n` in the param space (free,
     or `"fixed"`; `n > 5`), excludes `m`, and is written to the `m_rel`
     column of `bo_trajectory.csv` and `sim_params_*.csv`.
3. Runs `simulation.run_simulation(...)` (HOOMD). The pair-table
   cutoff is dynamic by default: `t_tol = tail_energy_cut / U_0`
   with `tail_energy_cut = 0.1`, i.e. the attractive tail at `rmax` is
   `0.1 kT` for every `U_0`. For a fixed cutoff put either `t_tol`
   or `rmax` in `sim_defaults` (each conflicts with `tail_energy_cut`).
   Every mode must give `rmax < L/2`, checked before HOOMD starts.
   The result dict carries `rmax`, `t_tol`, `tail_energy_cut`, `L`.
   Initialization is a Langevin segment on the repulsive branch of the
   same potential, cut at the well minimum (`t_init = 10`, the production
   `dt`). `mie_r0` uses `rmin = rmin_k * r0` (`rmin_k = 0.5`).
   The number of pairs with `r < rmin` in the configuration that starts
   production (GSD frame 0) is logged and returned as `n_pairs_below_rmin`,
   with `min_pair_distance`.
4. Converts GSD → S(q) via either `convert_to_SAXS` (MC-DFM) or
   `convert_to_SAXS_fft` (FFT-based, default `N_grid=600`), always from
   the GSD this evaluation's simulation wrote (`gsd_path` of
   `run_simulation`), never from another GSD in the folder;
   `scattering_kwargs` must not set `path`. The
   simulation and a saxs-fft target must use the same `N_grid`. In
   `mode="sim"` the objective infers each `datatype="sq"` target's
   `N_grid` from its q grid (`scattering.estimate_saxsfft_n_grid`) and
   raises before the first simulation if it differs from
   `scattering_kwargs["N_grid"]` by more than 5 %.
5. Compares against the experimental curve in log-space with `mse`
   (default), weighted `apdist` or `shift_rmse` (see **Curve metrics** above;
   the campaigns use `shift_rmse` with `compare_q_range=None`).
6. Sums `weight · loss` across datasets and appends a row block to
   `out_root/bo_trajectory.csv`.

Pass `parallel=True` plus `parallel_cfg=...` to submit one Slurm GPU
job per dataset per iteration via `parallel.submit_jobs` (see the
multithread example below); the master process is then CPU-only.

### `run_bo(...)` (`bo.py`)
A small BoTorch loop: `SingleTaskGP` + `qLogExpectedImprovement`,
optimized over the unit cube. Returns `(best_x_phys, history)`.
`run_bo(objective, ps, ffpath, max_evals, seed=0, batch_size=1, gp_log_dir=None, ...)`;
`max_evals` is the number of successful evaluations (`n_iters` was removed
2026-10-11: `max_evals = n_iters + 1`).

### Batch BO (`batch_size`)

One rule for every `batch_size` (1 included):

- **Batch size.** Each batch evaluates
  `q = min(batch_size, max_evals - successful so far)` points: `batch_size`
  points per batch until fewer remain; the last batch takes what is left.
- **First batch.** While there is no successful evaluation, a batch is the
  initial point (`"init"` of each parameter) plus `q - 1` scrambled Sobol
  points in the unit cube of the current box
  (`torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)`: its own
  generator, seeded with the BO seed, so the run is reproducible and the
  torch stream used by acquisition is untouched). With `batch_size=1` the
  first batch is the initial point alone. A first batch that fails entirely
  is followed by the initial point and the next Sobol points.
- **Later batches.** `q` points of qLogEI on a GP fitted to every successful
  evaluation, from `optimize_acqf(q=q, num_restarts=5, raw_samples=64,
  sequential=True)`: the points are picked one at a time, each one with the
  earlier ones of the batch as pending points. GP, Standardize and the
  optimizer settings are those of `batch_size=1`.
- **Counting.** `max_evals` counts every successful evaluation, first batch
  and resumes included. A failed evaluation is logged (FAILED block), not
  given to the GP and not counted; later batches fill it in. A batch with
  no successful evaluation counts as one failed attempt; `max_acq_attempts`
  (default 5) such batches in a row stop the run with `RuntimeError`. A
  batch with at least one success resets that count.
- **Execution.** `make_global_objective(...).evaluate_batch` gives each
  point its own eval id and `eval_XXX/` folder. With `parallel=True` the GPU
  jobs of every point of the batch are submitted at once (one
  `eval_XXX/_jobs/` and job names `i<eval>_d<k>` per point; eval ids are
  never reused, so job names do not repeat in a campaign). The trajectory
  block of eval k is written as soon as k and every earlier eval of the
  batch are done, so `bo_trajectory.csv` stays in eval-id order. Each point
  is polled by its own thread, so the master log shows one launcher status
  line per point and poll. With `parallel=False` the points are evaluated
  one after another in the master; `inverse.py` refuses `batch_size > 1` without `parallel=True`
  (startup check 8).

---

### Forward model

The defaults of `simulation.run_simulation` and
`scattering.convert_to_SAXS_fft` are the forward model shared by inverse
design and mapping training (ground truth and BO). Leave them at their
defaults and pass only `N` (each run states its own `N` next to its target
path), `density` and the potential parameters:

| Stage | Defaults |
|---|---|
| Pair potential | `mie_r0` table; dynamic cutoff `t_tol = 0.1/U_0`, no fixed `rmax`, `rmax < L/2`, `rmin = rmin_k * r0` with `rmin_k = 0.5` |
| Initialization | Repulsive branch of that potential, cut at the well, Langevin `t_init = 10` at the production `dt` |
| Langevin production | `kT = 1`, γ = 1, `dt = 1e-3`, `steps = 22_500_000` (450 GSD frames), `seed = 42` |
| saxs-fft | `N_grid = 600`, `frames = 'last:100'`, `step = 5`, `trim = slice(6, -6)`, `particle_diameter = 24.6` nm |

`tests/test_forward_model.py` pins these values.

---

## End-to-end workflow

1. **Build datasets.** For each experimental condition you have an
   S(q) (or I(q)) file for, instantiate `ExperimentalParams`,
   `SimulationParams`, and bundle them in a `Dataset`.
2. **Declare the parameter space.** Decide which mapping or sim
   parameters are global vs. per-dataset; freeze the rest with
   `"fixed"`.
3. **Make the objective.** Choose `mode` (`"map"` or `"sim"`),
   `scattering_method` (`"saxsfft"` or `"mcdfm"`), `metric`
   (`"mse"`, `"apdist"` or `"shift_rmse"`), `dp_coeff`, `plot_apdist`, `trim_tail`,
   and `sim_defaults` (`steps`, `N`, `device`, `plot`, …).
4. **Run BO.** `bo.run_bo_resumable(objective, ps, ffpath, out_root, max_evals=..., batch_size=...)`.
5. **Inspect outputs.** Each evaluation writes to
   `out_root/eval_XXX/<dataset_id>/`:
   - `DNA_assembly_<timestamp>.gsd` – HOOMD trajectory
   - `potential_energy.csv`, `potential_plot.png` (if `plot=True`)
   - `S(q)_data/average_structure_factor.{npy,png}`
   - `compare_to_exp[_saxsfft].png` – diagnostic overlay
   - `apdist_plots/` – phase-warp diagnostics (when `metric="apdist"`)
   - `sim_params_<id>.csv` – the resolved sim inputs for that eval

   - `shift_rmse_diagnostics.json` – loss components, peaks, parameters
     and fallbacks (when `metric="shift_rmse"`)

   Plus, at the run root:
   - `bo_trajectory.csv` – per-iteration block of every dataset's
     parameters and loss, with the iteration's total loss in the
     header line. Each dataset row also carries the audit columns
     `rmax`, `rmax_over_r0`, `t_tol`, `n_pairs_below_rmin` and, for
     `shift_rmse`, `rmse` (M4) and `shift`, and `m_rel` (blank unless
     the param space holds it). Older trajectories without these columns
     still load in `load_warm_start_from_trajectory`; a missing `m_rel` is
     reconstructed as `(m - 4)/(n - 5)`.
   - `loss_components.txt` – CSV, one row per successful (iteration,
     dataset): `rmse`, `shift`, `loss` and the iteration's `total_loss`.

---

## Resuming a run (walltime, maintenance, preemption)

`bo.run_bo_resumable(objective, ps, ffpath, out_root, max_evals=..., batch_size=..., gp_log_dir=...)`
is the entry point for a fresh start and for every restart. Resubmitting the
same master with the same `out_root` continues the run; no eval folder has
to be renamed or deleted by hand.

What a restart does:

- Loads every successful block of `out_root/bo_trajectory.csv` into the GP.
- Cap: `max_evals` successful evaluations in total, the first batch and
  every resume included. Failed and abandoned evaluations are logged and do
  not count. A restart that finds the cap reached returns at once.
- Never reuses an eval id: the next id is one past the largest id in the
  trajectory or among the `eval_XXX` folders.
- The folder of the evaluation that was running when the master stopped has
  no trajectory block. It gets an `ABANDONED` block in `bo_trajectory.csv`
  and an `ABANDONED` flag file, keeps all its files (its candidate is in
  `sim_params_<id>.csv`), and is never read again. Every eval id therefore
  has exactly one block.
- A batch cut off mid-way: the evals of the batch that have a trajectory
  block are loaded like any other; every later eval of the batch is
  `ABANDONED`, also one whose GPU job had finished but whose block was
  still waiting for an earlier eval (its `DONE` is not read; C23). The next
  batch refits the GP on every loaded point and acquires anew; its size is
  `min(batch_size, max_evals - loaded)`.
- Appends to `gp_log_dir/gp_log.jsonl` and `gp_log_dir/states/`; `n_train`
  (number of training points) continues from the loaded count and `batch`
  from the rows already there.
- If the kill cut the last line of `bo_trajectory.csv`, adds the missing
  newline so the next record starts on its own line; the cut row is not used.
- If the kill cut the last line of `gp_log.jsonl` (it is not valid JSON),
  moves that line to `gp_log_dir/gp_log_truncated.jsonl` and cuts
  `gp_log.jsonl` back to the line before; the master log says
  `[resume] .../gp_log.jsonl: last line (line N, B bytes) is not valid JSON
  (cut by a kill); moved to ...`. Each moved line is one record there: time,
  line number, byte offset, size, and the text exactly as written. The GP
  state saved just before that line stays in `gp_log_dir/states/` without a
  row. A complete last line that only lacks its newline is kept. Any earlier
  line that is not valid JSON stops the resume with `ValueError` before any
  evaluation and nothing is changed; that file needs a look by hand.
  `read_gp_log` skips a cut last line that has no newline (with a warning,
  without changing the file), so a killed run can be read before it is
  resumed; any other bad line raises.
- Raises before any evaluation if a recorded point lies outside the current
  search box or a `"fixed"` value differs from the trajectory: the settings
  changed since the run started. Resume with the original settings or use a
  new `out_root`.
- Reseeds torch with `seed`. The run continues on the same data but does not
  replay the candidates an uninterrupted run would have chosen.

Steps after maintenance, a walltime end or a preemption:

1. Check that the old master has stopped (`squeue -u $USER`). Run one master
   per `out_root`.
2. With `parallel=True`, a master that exits (normal end, an exception,
   or a TERM) cancels the GPU jobs it submitted; its log ends with
   `[launcher] SIGTERM: cancelled N job(s)` (or `master exit: ...`).
   - Walltime: the master sbatch scripts (`run_r4.sbatch`, `run_r32.sbatch`,
     `inverse_parallel.sbatch`) set `#SBATCH --signal=B:TERM@120`. Slurm
     sends TERM to the batch shell 120 s before the walltime, and
     `parallel/forward_term.sh` passes it on to python. Slurm's own
     SIGTERM at the walltime is not enough: in smoke test B (2026-11-22)
     the master was killed without cancelling, and its GPU jobs ran on.
   - To stop a master by hand, use `scancel --batch --signal=TERM <master id>`.
     A plain `scancel <master id>` is like the walltime kill and may leave
     the GPU jobs running.
   - GPU jobs are left running when the master is killed without that TERM
     (plain `scancel`, SIGKILL, node failure, out of memory), when the
     master script does not forward it, or when `scancel` fails (the log
     then says `scancel failed; cancel by hand: scancel <ids>`). Check with
   `squeue -u $USER -o "%i %j"`: the GPU jobs are named `i<eval>_d<k>`, e.g.
   `i37_d00` for eval 37, dataset `d0` (retries add `_r<n>`); `scancel` any
   that are left. Left running they only write into abandoned folders.
3. Resubmit the same sbatch script, from the same repo copy, with the same
   settings and `out_root`.
4. Check the first lines of the new master's log:
   `[resume] .../bo_trajectory.csv: N successful, M failed or abandoned evaluation(s)`,
   `[resume] eval_XXX has no trajectory block: ABANDONED, not reused, not read`,
   `[resume] next eval_id=...; successful evaluations N of max_evals=<cap>; left ...; batch_size=...`.
   `bo.inspect_resume(out_root)` gives the same numbers without writing.

Runs started from a commit before this rule (before `449be0e`,
2026-10-09) reuse the id of the abandoned folder; for such a run, rename
that folder by hand before resubmitting.

---

## GP log (`gp_log_dir`, format version 2)

With `gp_log_dir`, `run_bo` writes one row per batch to
`gp_log_dir/gp_log.jsonl` and one GP state per row to
`gp_log_dir/states/ntrain_<n>_attempt_<k>.pt`, plus a final refit of the
whole sample (`stage="final"`, `ntrain_<n>_final.pt`) that picks nothing.
Nothing in the log is fed back into acquisition; logging or not gives the
same candidates.

Row keys (version 2, written since 2026-10-11):

| Key | Meaning |
|---|---|
| `gp_log_version` | 2 |
| `batch` | Number of the GP batch, 1, 2, ... across resumes. Batch 1 is the first one the GP picks; the batch before it (initial point + Sobol points) has no GP and no row. A batch that was cut off or failed keeps its number; `None` for `final` |
| `n_train`, `stage`, `attempt` | Training points of this GP; `acquisition` or `final`; retries at the same `n_train` count up |
| `param_names`, `lengthscale`, `outputscale`, `noise`, `mean_constant`, `standardize_mean`, `standardize_std` | GP hyperparameters (`units` in the row) |
| `q`, `eval_ids` | Points in the batch and their eval ids (`[]` for `final`) |
| `acq_value`, `acq_value_steps` | qLogEI of the whole batch; step `i` is qLogEI of points `0..i` (sequential picks); `acq_value` is the last step |
| `candidates_unit`, `candidates_phys`, `candidates_post_mean_loss`, `candidates_post_std_loss` | One entry per point of the batch: position and latent posterior in loss units |
| `best_*` | Best observed point so far, its loss and posterior |
| `state_file` | The `states/*.pt` of this row (GP `state_dict`, `train_x`, `train_y`) |

Reading: `bo.read_gp_log(gp_log_dir)` returns every row in this layout.
Rows of version 1 (C15, one candidate per row; e.g. R3.2, which runs a
pinned copy) are converted when read: `candidate_*` becomes a one-entry
`candidates_*`, `next_eval_id` becomes `eval_ids`, `batch` is the row's
place among the acquisition rows; `gp_log_version` stays 1.
`read_gp_log(..., raw=True)` gives the rows as written.
`bo.load_gp_model(state_file)` and `bo.load_gp_posterior(state_file, X_unit)`
read the states of both versions. A file with both versions (a run resumed
across the change) reads as one sequence.

---

## Inverse design (`inverse.py`)

`inverse.py` runs BO against one target S(q), over simulation parameters
(`mode="sim"`; the two-step route, step 1) or, with `CONFIG["mapping"]`, over
experimental conditions through a mapping file (the one-step route, R7; see
**Mapping files and one-step inverse design** below). A campaign is one
Python module that defines `CONFIG`; the
driver holds no campaign values. `campaigns/inverse/inverse-example/config.py`
shows the format (a 3-evaluation smoke test, not a campaign);
`config_batch.py` next to it is the batch-BO example (3 batches of 4). Target
generation lives in `campaigns/inverse/inverse-targets/`.

```bash
python inverse.py CONFIG.py              # start, or resume the run in out_root
python inverse.py CONFIG.py --check      # startup checks + resume state; no simulation, no files
python inverse.py CONFIG.py --summary    # rewrite the summary from bo_trajectory.csv
```

`CONFIG["metric_kwargs"]` (default `{}`) overrides the metric's defaults,
e.g. `{"lambda_shift": 0.0}` for no spacing penalty (curves still aligned on
x = q/q1; R6.8). Keys are checked by `metrics.shift_rmse_params` at startup;
the value is locked on a resume. Runs started before this key existed resume
with `{}`.

Smoke-test overrides: `--out DIR`, `--target FILE`, `--parallel true|false`,
`--steps N` (production steps), `--device cpu|gpu`. They are recorded in
`out_root/inverse_config.json`; `--steps` is part of the run's identity.

### `CONFIG` fields

| Field | Meaning |
|---|---|
| `target` | Target S(q), `.npy` `(N, 2)` `[q (1/Å), S]` |
| `N` | Particle number; the only forward-model argument (README **Forward model**) |
| `density` | Fixed number density |
| `search` | Flat `ParamSpace`. Without a mapping: `U0`, `r0`, `n` and exactly one of `m`, `m_rel`. With a mapping: exactly its conditions (`L_bridge`, `C_anchor`, `C_NaCl`). Each `{"bounds": (lo, hi), "init": x}` or `{"fixed": x}` |
| `mapping` | Default `None` (search over simulation parameters). A mapping file (`mapping.py`): BO over its conditions, coefficients fixed from the file (bo `mode="map"`). Its content (sha256, coefficients) is locked on a resume; runs started before this key existed resume with `None` |
| `max_evals` | Successful evaluations in total: first batch and acquisitions, resumes included (README **Batch BO**) |
| `out_root` | Output directory (relative paths: from the working directory) |
| `gp_log_dir` | GP log (C15); default `<out_root>/gp_log` |
| `bo_seed` | torch seed of `run_bo`; default 0 |
| `batch_size` | Points per batch; default 1. `> 1` needs `parallel=True`. Locked on a resume |
| `potential`, `metric`, `scattering` | Chosen by name: `mie_r0`, `shift_rmse`, `saxsfft` (the only values so far) |
| `compare_q_range` | Must be `None` (shift_rmse compares over the curve overlap) |
| `mc_dfm_root` | MC-DFM path for the master and the GPU jobs; default `$MC_DFM_ROOT` |
| `parallel` | `True` or `False`, no default (below) |
| `parallel_cfg` | With `parallel=True`: `partition`, `account`, `mem`, `time`, `module_loads`, `venv_activate`, optional `gpus`, `poll_interval`, `max_wait`, `max_job_retries`. `code_root` is this repo copy |

Fixed by the driver: `shift_rmse` with `metric_kwargs={}` (its defaults),
`trim_tail=0`, `scattering_kwargs={}`, STGP, dataset id `d0`.

### Startup checks

Any failure stops the run before the first simulation (exit code 2):

1. the target exists and is a finite `(N, 2+)` array; its md5 is recorded
   (it identifies the target on a resume);
2. the target's saxs-fft `N_grid` equals the simulation side's (C6);
3. first-peak detection with the `metric_kwargs` in use: a dispersed target
   is reported with a warning and the run continues under the metric's
   dispersed rule (no alignment, spacing term `dispersed_shift`); a target
   that is not dispersed must have a `find_peaks` peak. `shift_rmse(target,
   target)` must be 0 (this also checks the asymptote band);
4. `compare_q_range` is `None`;
5. `rmax < L/2` and `n > m` on a grid over the search box (6 points per
   free axis plus the initial point), with `m = 4 + m_rel (n - 5)`; with a
   mapping the grid is over the conditions, each point is mapped and the
   mapped `(U0, n, m)` must also pass `datasets.check_mapped_params`;
6. the `ParamSpace` passes the `mode="sim"` rules; with `m_rel`, the lower
   bound (or fixed value) of `n` is above 5 and `m_rel` lies in `[0, 1]`;
7. on a resume, the target's md5, `N`, `density`, `search`, the three names,
   `compare_q_range`, `bo_seed`, `batch_size`, `gp_log_dir` and `--steps`
   equal the values in `out_root/inverse_config.json`. Only `max_evals` and
   the parallel settings may change. `batch_size` is locked: it sets the
   first batch and every acquisition, so a run whose batch size changed
   would not be one method. `gp_log_dir` is compared relative to
   `out_root` when it lies inside it, so a run folder moved as a whole
   still resumes;
8. `batch_size > 1` needs `parallel=True`. With `parallel=False` the master
   evaluates the points of a batch one after another on its one GPU: a
   batch of q takes q times as long as one evaluation, so the run takes as
   long as with `batch_size=1` while the GP is refitted only once per q
   evaluations and each point is chosen with less data. A batch pays off
   only when its q simulations run at the same time, one GPU job each.
9. with a mapping: the search holds exactly its conditions, its `d_si` is
   the dataset's, and check 2 (`N_grid`) runs as without one.

### Outputs

The usual BO outputs (`bo_trajectory.csv`, `loss_components.txt`,
`eval_XXX/d0/`, `gp_log/`), plus:

- `inverse_config.json`: target path and md5, the rmax check, the locked
  settings, and one entry per start (time, commit, uncommitted changes,
  host, Slurm job id, `max_evals`, parallel settings);
- `inverse_summary.json` / `.txt`: best evaluation (id, folder, loss, `rmse`,
  `shift`, U0, r0, n, m, `m_rel`, density), counts of successful, failed and
  abandoned evaluations, target md5 and the commit(s). Written at the end;
  `--summary` rewrites it at any time. With a mapping, also the mapping
  file and the conditions of the best evaluation.

### Mapping files and one-step inverse design

A trained mapping is handed over as one JSON file (`mapping.py`): form
(`physics` so far), conditions, outputs, coefficients, the fixed constants of
`datasets.physics_map` (a file whose constants differ from the code is
refused) and its source. `mapping.load_mapping(path).apply({"L_bridge": ...,
"C_anchor": ..., "C_NaCl": ...})` returns `{r0, U0, n, m}`.

```bash
# coefficients of one evaluation of a training bo_trajectory.csv -> mapping file
python mapping.py export TRAJECTORY EVAL_ID OUT.json --run R3.2
```

Files in the repo: `campaigns/r3.2-physics-validate/mapping/r3.2_eval056.json`
(R3.2 best evaluation; exported from
`campaigns/r6.10-translation/inputs/r3.2_eval_056.csv`) and
`campaigns/r3.1-gt/mapping/ground_truth.json` (written by
`campaigns/r3.1-gt/write_mapping.py`). Training does not write a mapping
file by itself yet; export it after the run.

One-step inverse design: `CONFIG["mapping"]` names the file and `search`
holds its conditions. bo `mode="map"` then takes each condition from the
`ParamSpace` when it is there and from `dataset.exp` otherwise (training:
none in the `ParamSpace`, files as before); the conditions in the
`ParamSpace` get their own columns after `m_rel` in `bo_trajectory.csv`,
`sim_params_*.csv` and failed rows, so a resume reads them back.

Search box: `mapping.physics_condition_box(mapping, r0_range, u0_range,
salt_range, l_bridge_min)`, for the given salt range the largest box in x
whose image lies inside the r0 and U0 ranges, with L_bridge at least
`l_bridge_min` (5 bp in the R7 campaigns). Campaigns (config and submission
steps in each folder): `campaigns/inverse/r7.1-onestep-fcc0.05/` (R6.5
target), `r7.1b-onestep-fcc0.10/` (R6.4 target, λ = 1, as R6.4) and
`r7.1c-onestep-fcc0.10-lam0/` (λ = 0, as R6.8a), and the HS set on the R6.6
target, whose spacing is out of the mapping's reach (r0 >= 1.894 in the box):
`r7.1d-onestep-hs-fluid/` (λ = 1, as R6.6), `r7.1e-onestep-hs-lam0/` (λ = 0,
as R6.8b) and `r7.1f-onestep-hs-lam2/` (λ = 2, as R6.8c). Each R7 campaign
takes the target, the r0 and U0 ranges and the `metric_kwargs` of its R6
counterpart. The rescaled HS set (TIMELINE 4.4) is R7.1d–f with only the
target changed, to the HS fluid at σ_HS = 2 (same φ; generation in
`campaigns/inverse/inverse-targets/README.md`): `r7.1g-onestep-hs-s2/`
(λ = 1), `r7.1h-onestep-hs-s2-lam0/` (λ = 0) and `r7.1i-onestep-hs-s2-lam2/`
(λ = 2). λ here is the code's `lambda_shift`; the paper writes the loss
as λ·spacing + (1 − λ)·M4 with λ = λ_old/(1 + λ_old), so λ_old 0, 1, 2 are
λ 0, 1/2, 2/3 there. `campaigns/r7.1j-hs-s2-long/` (TIMELINE 4.5) reruns the best
evaluation of each of R7.1g–i as a fixed point at twice the length (no BO).

### `parallel=False` and `parallel=True`

The sbatch templates are in `campaigns/inverse/inverse-example/`
(`inverse_sequential.sbatch` for `False`, `inverse_parallel.sbatch` for
`True`); both run `inverse.py` from a pinned repo copy given by `INV_REPO`. With one target, an evaluation is one
simulation either way: with `batch_size=1`, `parallel=True` changes where the
master runs and how a lost GPU is handled, not the time per evaluation. With
`batch_size > 1` (`parallel=True` only) the q simulations of a batch run at
the same time. `config_batch.py` is a batch example (`batch_size=4`,
`max_evals=12`, GPU jobs on `gpu-a40`).

`parallel=False`: the master holds one GPU and runs each simulation itself.

- Walltime end, maintenance or preemption kills the master and the
  simulation in progress. Nothing is left running. Resubmit the same
  command; that evaluation becomes `ABANDONED` and up to one simulation's
  GPU time is lost.
- On a preemptible partition, whether Slurm requeues the job or cancels it
  depends on the partition; a requeued job reruns the script, which resumes
  by itself. The R3.2 setup notes `ckpt-g2` jobs are limited to 6 h, so an
  80 h master there needs repeated resubmission.

`parallel=True`: the master runs on a CPU node; each evaluation submits one
GPU job (`parallel_cfg`) and polls its flag files.

- A preempted or failed GPU job (seen through `sacct`, e.g. `PREEMPTED`) is
  resubmitted up to `max_job_retries` times in the same folder; if every try
  fails, the evaluation fails, is not counted, and BO acquires a new
  candidate (up to 5 attempts per step). The master keeps running.
- A GPU job without a result after `max_wait` (queued or running) is
  given up: the launcher `scancel`s it, waits until `squeue` no longer
  lists it (up to 300 s), and only then resubmits it in the same folder
  (`[launcher] max_wait exceeded: cancelling ...` in the master log).
- Each submission writes a new token to `eval_XXX/<ds>/OWNER` and passes
  it to its worker. A worker whose token is no longer in `OWNER` (an older
  submission that is still running or starts late) exits with status 3 and
  writes nothing into the folder, so it cannot overwrite or delete the
  newer job's flags or S(q). Files of an earlier attempt (a partial GSD,
  `potential_energy.csv`) stay in the folder; the S(q) is computed from the
  current attempt's own GSD.
- Walltime end of the master: 120 s before it, Slurm sends TERM to the
  batch shell (`#SBATCH --signal=B:TERM@120`), which passes it on to python
  (`parallel/forward_term.sh`). The master then cancels the GPU jobs of the
  current batch (see **Resuming a run**, step 2). Resubmit the master. A
  new master sbatch script must keep both pieces: the `--signal` line, and
  `run_forward_term python3 ...` instead of a bare `python3 ...`
  (`tests/test_forward_term.py` checks the three scripts).
- Maintenance stops both; resubmit the master afterwards.

Either way the walltime should end before a maintenance window starts, and
the restart follows **Resuming a run** above.

---

## Example: train a digital twin with the multithread feature

The script below has the layout of the 9-sample test
(`testing/digitwin_test/two_mapping_coeff/9_sample_test/multithread/`),
rewritten for the physics-based mapping (2026-10-09): it fits two
mapping coefficients (`k`, `A`) over 9 experimental conditions with the
other three frozen. The full R3.2 campaign (24 conditions, all five
coefficients) is `campaigns/r3.1-gt/` (ground truth) and
`campaigns/r3.2-physics-validate/` (training). Each BO iteration submits 9 GPU jobs
in parallel through `DNA_digitwin/parallel/`; the master process runs
on a CPU node.

> **Note on candidates.** The `CANDIDATES` list below is just an
> illustrative choice — `(L_bridge, C_anchor)` pairs that span the two
> experimental axes the chosen mapping coefficients (`k` from
> `r0_sigma`, `A` from `U0_from_gaussian`) are sensitive to. For a
> different training session you should pick candidates that
> **(a)** vary the experimental inputs the coefficients you are
> optimizing actually depend on (e.g. add a temperature/`C_NaCl`
> sweep if those parameters enter the mapping you are training), and
> **(b)** have matching experimental S(q) / I(q) curves available.
> The number of candidates is also free to choose — fewer candidates
> mean faster iterations but a less constrained fit; more candidates
> mean stronger global constraints at higher per-iteration cost.

```python
import os
import sys

CODE_ROOT      = "/path/to/DNA_digitwin"
MC_DFM_ROOT    = "/path/to/MC-DFM"
FORMFACTOR     = os.path.join(CODE_ROOT, "formfactors", "sasmodels_sphere_fit.txt")

sys.path.append(CODE_ROOT)
sys.path.append(MC_DFM_ROOT)

from datasets import ExperimentalParams, SimulationParams, Dataset
import bo

OUT_ROOT = "./Optimization_Results"

CANDIDATES = [
    # (L_bridge [bp], C_anchor [molecules/siNP], experimental S(q) file)
    (20.0,  95.0, "/path/to/exp/d0_sq.npy"),
    (40.0,  95.0, "/path/to/exp/d1_sq.npy"),
    (80.0,  95.0, "/path/to/exp/d2_sq.npy"),
    (20.0, 110.0, "/path/to/exp/d3_sq.npy"),
    (40.0, 110.0, "/path/to/exp/d4_sq.npy"),
    (80.0, 110.0, "/path/to/exp/d5_sq.npy"),
    (20.0, 125.0, "/path/to/exp/d6_sq.npy"),
    (40.0, 125.0, "/path/to/exp/d7_sq.npy"),
    (80.0, 125.0, "/path/to/exp/d8_sq.npy"),
]

datasets = []
for idx, (L_bridge, C_anchor, exp_path) in enumerate(CANDIDATES):
    ds = Dataset(
        id       = f"d{idx}",
        exp_path = exp_path,
        exp      = ExperimentalParams(L_bridge=L_bridge, C_anchor=C_anchor, C_NaCl=10.0),
        sim      = SimulationParams(density=0.005),   # density is fixed; r0, U0, n, m mapped
        out_dir  = os.path.join(OUT_ROOT, f"d{idx}"),
        datatype = "sq",                     # set "iq" if files are I(q)
    )
    datasets.append(ds)

FIXED = {"K_s": 0.07, "a_m": 3.2, "delta": 3.2}

param_cfg = {
    "k": {"bounds": (0.4, 0.9),  "init": 0.76},
    "A": {"bounds": (0.85, 2.5), "init": 2.0},
    **{name: {"fixed": v} for name, v in FIXED.items()},
}
ps = bo.ParamSpace(param_cfg)

print(bo.describe_training_config(ps, mode="map"))

PARALLEL_CFG = {
    "partition":     "gpu-a40",
    "account":       "zeelab",
    "gpus":          1,
    "mem":           "10G",
    "time":          "02:00:00",
    "module_loads":  ["ssmc/miniconda/3.9", "cuda/11.8.0"],
    "venv_activate": "/path/to/hoomd-venv/bin/activate",
    "code_root":     CODE_ROOT,
    "mc_dfm_root":   MC_DFM_ROOT,
    "poll_interval": 15.0,
    "max_wait":      4 * 3600,
}

os.makedirs(OUT_ROOT, exist_ok=True)
objective = bo.make_global_objective(
    datasets          = datasets,
    ps                = ps,
    ffpath            = FORMFACTOR,
    out_root          = OUT_ROOT,
    trim_tail         = 0,
    sim_defaults      = {"N": 5000, "device": "gpu", "plot": False},
    mode              = "map",
    scattering_method = "saxsfft",
    scattering_kwargs = {},                  # forward-model defaults (N_grid=600)
    metric            = "shift_rmse",
    compare_q_range   = None,                # shift_rmse compares over the curve overlap
    parallel          = True,
    parallel_cfg      = PARALLEL_CFG,
)

best_x_phys, history = bo.run_bo_resumable(
    objective_fn = objective,
    ps           = ps,
    ffpath       = FORMFACTOR,
    out_root     = OUT_ROOT,
    max_evals    = 21,                       # successful evaluations, resumes included
    seed         = 42,
    batch_size   = 1,                        # > 1: q evaluations' GPU jobs at once
)

best = ps.decode(best_x_phys)
print(f"Optimized k = {best['k']:.4f}")
print(f"Optimized A = {best['A']:.4f}")
print(f"Best loss   = {history[-1]:.6f}")
```

### Switching off multithreading

Set `parallel=False` (and drop `parallel_cfg`) in
`make_global_objective` to run all per-dataset evaluations
sequentially in the same process. The objective signature, outputs,
and `bo_trajectory.csv` format are identical; only the wall-clock
behaviour changes.

### Switching mode

Replace the mapping coefficients in `param_cfg` with
sim parameters (e.g. `"density"`, `"r0"`, `"U0"`, `"n"`, `"m"` or `"m_rel"`) and pass `mode="sim"` to
`make_global_objective`. `bo._validate_param_mode` rejects any name the mode does not allow
(e.g. mapping coefficients in `"sim"` mode, or sim parameters in `"map"` mode).
