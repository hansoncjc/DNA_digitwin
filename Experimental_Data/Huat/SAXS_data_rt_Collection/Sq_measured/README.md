# Huat room-temperature collection: measured S(q)

Measured **S(q)** for the 22 bridged room-temperature curves, made from the raw I(q) in the
parent folder by `measured_sq.py`. Method accepted by the author on 2026-12-01 (TIMELINE 2.2;
vault note `01_Blocks/01_Experiment/Huat_Data_re_Processing.md`).

## Folder layout

```
SAXS_data_rt_Collection/
├── <name>.npy              raw I(q), [q, I, sigma] (42 files, unchanged)
└── Sq_measured/
    ├── measured_sq.py      I(q) -> S(q) (this method)
    ├── <name>_sq.npy       S(q), [q, S, sigma_S], 22 bridged curves
    ├── fit.json            fitted parameters, versions, input md5, flags
    └── README.md
```

## Method

$$I(q) = c\,P(q)\,S(q) + B \quad\Rightarrow\quad S(q) = \frac{I(q) - B}{c\,P(q)},\qquad \sigma_S = \frac{\sigma}{c\,P(q)}$$

1. **P(q)**: sasmodels `sphere`, Gaussian radius distribution (35 points over ±3 sigma), no
   smearing, background 0. R and pd come from one joint bumps Levenberg-Marquardt fit of the 17
   dispersed no-bridge curves (`*_bridge_00` minus C20 at 20, 30, 40 mM, which self-aggregate)
   in q 0.015-0.16 Å⁻¹: shared R and pd, a scale and a background >= 0 for each curve.
   Result: R = 123.49 ± 0.08 Å, pd = 0.1268 ± 0.0007, chi2_red = 1.39.
2. **c and B per bridged curve**: with R and pd fixed, fit I = c P + B (B >= 0) in the
   normalization window q 0.033-0.12 Å⁻¹, where S ≈ 1 is assumed.
3. **Divide** on the full measured q grid (no trimming).

Weights: dy = sqrt(sigma² + (0.03 I)²). No empirical correction r(q).

The functions follow `report/scripts/sasmodels_fit.py` of the Pq debug report (the author's earlier
P(q) report; vault `01_Blocks/01_Experiment/Huat_Data_Pq_selection.md`).
chi2_red is computed from the residuals. With bumps >= 1.0 this equals `FitProblem.chisq()`
(checked: 1.3864 for the 17-curve fit). In bumps 0.9.3, `FitProblem` given a list (even of one
curve) returns a `MultiFitProblem` whose `chisq()` raises `AttributeError`, so
`sasmodels_fit.py` needs bumps >= 1.0, while this script runs with both.

## Use in BO

Point `exp_path` at `<name>_sq.npy` with `datatype="sq"` (the default) and `trim_tail=0`.
`Dataset.load_exp_curve` reads the first two columns, [q, S].

Before using the curves:

- **q range**: the files keep the full measured q. S falls below 1 above q ≈ 0.10 Å⁻¹ (median
  S 0.93 in 0.10-0.11, 0.74 in 0.11-0.12, about 0.3 or less above 0.12): the measured I drops
  below a flat background there. Keep the loss q range below about 0.10 Å⁻¹.
- **`chol_140_nacl_00_bridge_20`** is flagged in `fit.json` (1800 mm only, q <= 0.116,
  sigma/I ≈ 37 % at q = 0.05; its background is 3.4 times I at q = 0.075). It is produced but
  is **not a BO target**.
- **Known model mismatch**: S is about 10-20 % above 1 in q 0.06-0.075 in every curve (also in
  the no-bridge curves divided by P). This is the polydisperse sphere's error, which r(q) would
  correct; r(q) is not used.
- **Low q**: S rises below q ≈ 0.006 (also in the no-bridge curves). Not treated here.
- The window rescales S as a whole through c: the first-peak height carries about 5-10 %
  uncertainty from the window; peak positions and the shape within a curve do not depend on it.
- c is in sasmodels units (sphere `scale`), not the units of the Pq debug report; S does not depend
  on them.

## Regenerate

```bash
python measured_sq.py            # --data ..  --out .  by default
```

Needs `numpy`, `sasmodels` and `bumps` (made with sasmodels 1.0.9, bumps 0.9.3, numpy 2.3.4;
the versions are recorded in `fit.json`; reproduced with sasmodels 1.1.0, bumps 1.0.3 locally
and on hyak). `tests/test_measured_sq.py` checks the files against
the raw data and `fit.json`, and checks the extraction on synthetic curves.

## Citation

- sasmodels: https://github.com/SasView/sasmodels
- bumps: https://github.com/bumps/bumps
- both as used by SasView: https://www.sasview.org
