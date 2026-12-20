# Huat room-temperature collection: measured S(q)

Measured **S(q)** for the 22 bridged room-temperature curves, made from the raw I(q) in the
parent folder by `measured_sq.py`. Method accepted by the author on 2026-12-01 (TIMELINE 2.2;
vault note `01_Blocks/01_Experiment/Huat_Data_re_Processing.md`); P(q) replaced by the silica + DOPC
sphere on 2026-12-04 (TIMELINE 2.5 chose it, 2.6 applied it; vault note
`01_Blocks/01_Experiment/Huat_Data_Pq_selection.md`, section 10).

## Folder layout

```
SAXS_data_rt_Collection/
├── <name>.npy              raw I(q), [q, I, sigma] (42 files, unchanged)
└── Sq_measured/
    ├── measured_sq.py      I(q) -> S(q) (this method)
    ├── reference/          silica + DOPC SAXS curve for P(q), with its source (README.md)
    ├── <name>_sq.npy       S(q), [q, S, sigma_S], 22 bridged curves
    ├── fit.json            fitted parameters, versions, input md5, flags
    ├── targets_config.json settings for BO: target list, conditions, exclusions, loss
    ├── targets/            processed targets for BO (19 curves) and targets.json
    └── README.md
```

## Method

$$I(q) = c\,P(q)\,S(q) + B \quad\Rightarrow\quad S(q) = \frac{I(q) - B}{c\,P(q)},\qquad \sigma_S = \frac{\sigma}{c\,P(q)}$$

1. **P(q)**: sasmodels `sphere`, Gaussian radius distribution (35 points over ±3 sigma), no
   smearing, background 0. R and pd come from a bumps Levenberg-Marquardt fit of the SAXS curve of
   silica + DOPC bilayer, no DNA (`reference/Silica_DOPC_SAXS.npy`, Chiang et al. 2025 Fig. 2A),
   in q 0.015-0.16 Å⁻¹, with a scale and a background >= 0.
   Result: R = 127.73 ± 0.35 Å, pd = 0.1338 ± 0.0025, chi2_red = 1.16 (errors statistical only).
   First minimum of P at q = 0.0351 Å⁻¹. R depends on the start of the fit window (127.6-129.5 Å
   for starts 0-0.03); read it as a parameter of this procedure, not as the particle size.
   - Until 2026-12-04 (TIMELINE 2.2): joint fit of the 17 dispersed no-bridge curves of this
     collection in the same window, R = 123.49 ± 0.08 Å, pd = 0.1268 ± 0.0007, chi2_red = 1.39
     (git history before this change).
2. **c and B per bridged curve**: with R and pd fixed, fit I = c P + B (B >= 0) in the
   normalization window q 0.033-0.12 Å⁻¹, where S ≈ 1 is assumed.
3. **Divide** on the full measured q grid (no trimming).

Weights: dy = sqrt(sigma² + (0.03 I)²). No empirical correction r(q).

The functions follow `report/scripts/sasmodels_fit.py` of the Pq debug report (the author's earlier
P(q) report; vault `01_Blocks/01_Experiment/Huat_Data_Pq_selection.md`).
chi2_red is computed from the residuals. With bumps >= 1.0 this equals `FitProblem.chisq()`
(checked: 1.3864 for the earlier 17-curve fit). In bumps 0.9.3, `FitProblem` given a list (even of one
curve) returns a `MultiFitProblem` whose `chisq()` raises `AttributeError`, so
`sasmodels_fit.py` needs bumps >= 1.0, while this script runs with both.

## Use in BO

Use the processed targets: `exp_path` at `targets/<name>_sq.npy`, `datatype="sq"` (the default)
and `trim_tail=0`, with the loss settings of `targets_config.json` (section "BO targets").
`Dataset.load_exp_curve` reads the first two columns, [q, S]. The `<name>_sq.npy` files in this
folder are not processed; using them directly gives no error, but their negative points then
enter the loss.

About the curves:

- **q range**: the files keep the full measured q. S falls below 1 above q ≈ 0.10 Å⁻¹ (median
  over the 21 usable curves: S 0.88 in 0.10-0.11, 0.62 in 0.11-0.12, 0.08 in 0.12-0.13): the
  measured I drops below a flat background there. Keep the loss q range below about 0.10 Å⁻¹.
- **`chol_140_nacl_00_bridge_20`** is flagged in `fit.json` (1800 mm only, q 0.0045-0.116,
  sigma/I ≈ 37 % at q = 0.05; its background is 3.4 times I at q = 0.075). It is not one of the "21
  usable curves" counted here. Its first peak (q1 0.0127) is usable, its S above q ≈ 0.03 is not
  (TIMELINE 2.8; vault note `01_Blocks/01_Experiment/Huat_Data_zero_salt.md`, section 5). It is a BO
  target since TIMELINE 2.11, over the same q range as the others (author, 2026-12-19).
- **Known model mismatch**: S is 1.16-1.25 in q 0.06-0.075 (mean per curve, 21 usable curves).
  This is the polydisperse sphere's error, which r(q) would correct; r(q) is not used.
- **Second peak group**: the smoothed maximum in q 0.02-0.0335 is above that in 0.006-0.02 in 4 of
  the 21 usable curves (`chol_020_nacl_10`, `chol_020_nacl_20`, `chol_060_nacl_30`,
  `chol_060_nacl_40`, all bridge 20); with the earlier 17-curve P(q), 0 of 21.
- **Low q**: S rises at the lowest q (also in the no-bridge curves and in the DOPC reference).
  Not treated in these files.
- The window rescales S as a whole through c: the first-peak height carries about 5-10 %
  uncertainty from the window (measured with the earlier P(q)); peak positions and the shape within
  a curve do not depend on it.
- c is in sasmodels units (sphere `scale`), not the units of the Pq debug report; S does not depend
  on them.

## BO targets

Decided with the author on 2026-12-01 (TIMELINE 2.1; vault note
`02_Logs/02_testings/2026-12-01 Loss_measured_curves.md`) and revised on 2026-12-06 (TIMELINE 2.6,
same note, second version: low q kept, first peak by prominence);
C_anchor 140 at 0 mM added on 2026-12-19 (TIMELINE 2.8, 2.11). `measured_scattering_processing.py`
(repo root) holds the steps, `targets_config.json` the settings of this data set. Step, the same
for every curve:

- **Drop non-finite rows and S <= 0**: `metrics.py` clips S <= 0 to 1e-12 before the log. In the
  comparison window only the 0 mM curves have any (4, 4 and 6 points; C_anchor 140: 85 points, all
  above q 0.03, where the points left have a median S of 3.3 in q 0.06-0.10). Above q 0.10 every
  curve has some, so the mean S there is biased up; the loss does not use q above 0.10.
- Every q is kept, the low-q rise included: the targets start at the first measured q
  (0.0026-0.0035; C_anchor 140 at 0 mM 0.0045). Until 2026-12-06 each target was cut at the first q where the smoothed S drops
  below 1.

`targets/targets.json` records the first q, the number of points dropped and the md5 of each file.

Loss settings (`shift_rmse`; virtual-data campaigns keep the defaults):

- `peak_prominence` 0.45: a first peak is a `find_peaks` peak of the smoothed S (Savitzky-Golay
  5, 2) in the search window with prominence >= 0.45; the lowest-q one is taken; none means
  dispersed. On these S(q): first peaks of the 15 aggregated targets 0.585-1.425 (q1
  0.0106-0.0141); largest feature of the 3 targets at 0 mM 0.057-0.212, of the 17 no-bridge
  curves (no structure) 0.045-0.223, mostly at q 0.027-0.029 (P(q) model error). 0.45 is about
  twice the largest of the no-bridge curves. The s_max rule (`dispersed_delta`) is not used: with
  this P(q) the second peak group (q 0.025-0.029) is taller than the first peak in several
  curves, and with low q kept the low-q rise enters the search window.
- `peak_search_range` [0.006, 0.03]: 0.03 stays below the first minimum of P(q) (0.0351), where
  dividing by a small P amplifies the noise. 0.006 is the `shift_rmse` default.
- `dispersed_shift` 0.5: a simulation with no peak against a target with a peak (or the reverse)
  pays 0.5 instead of the spacing term. With 0, a flat S = 1 ties the target with its log contrast
  doubled and beats anything taller, which made R4 prefer dispersed simulations.
- `intensity_scale` "none": measured S is 1.03-1.19 in the asymptote band.
- `compare_q_range` [0, 0.10]: the comparison starts at the higher of the first q of the target
  and of the simulated curve, and ends at 0.10.
- Cost of keeping low q: the measured S rises to about 2 at q 0.0035. A simulated curve equal to
  the target except for this rise scores 0.13-0.27. On the R7.1 simulated curves (not run at these
  conditions; S about 0.25 at q 0.0035) q < 0.006 carries 55-68 % (median) of the squared error.

Not targets: C20 at 20, 30, 40 mM. They aggregate without the bridge too, at about half the spacing
of the bridged samples, while the mapping describes bridge-mediated attraction at a spacing given by
the bridge (author, 2026-12-19; same vault note, section 8).

The order of the target list is fixed: campaigns use the index as dataset id (`d0`, `d1`, ...), so
a new target goes to the end.

After a change of the JSON or of the S(q) files, from the repo root:

```bash
python measured_scattering_processing.py Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/targets_config.json
```

## Regenerate

```bash
python measured_sq.py            # --data ..  --ref reference/Silica_DOPC_SAXS.npy  --out .  by default
```

Needs `numpy`, `sasmodels` and `bumps` (made with sasmodels 1.1.0, bumps 1.0.3, numpy 2.3.4,
locally; the versions are recorded in `fit.json`. The first version, with the 17-curve P(q), was
made with sasmodels 1.0.9, bumps 0.9.3 and reproduced with 1.1.0 / 1.0.3 locally and on hyak).
`tests/test_measured_sq.py` checks the files against the raw data, the reference and `fit.json`,
and checks the extraction on synthetic curves.

## Citation

- sasmodels: https://github.com/SasView/sasmodels
- bumps: https://github.com/bumps/bumps
- both as used by SasView: https://www.sasview.org
