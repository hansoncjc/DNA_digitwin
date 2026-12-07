"""Measured S(q) from SAXS I(q) for the Huat room-temperature collection.

Method (Pq debug report, priorities 1 + 2, no empirical correction r(q)):

1. P(q): polydisperse sphere (sasmodels ``sphere``, Gaussian radius
   distribution, 35 points over +-3 sigma, no smearing, background 0).
   R and pd come from a fit to the SAXS curve of silica + DOPC bilayer
   (Chiang et al. 2025 Fig. 2A; ``reference/Silica_DOPC_SAXS.npy``, see
   ``reference/README.md``) in q 0.015-0.16, with scale and background >= 0
   free (bumps LM). TIMELINE 2.5, author's choice of 2026-12-02. Until
   2026-12-04 (TIMELINE 2.2) R and pd came from a joint fit of the 17
   dispersed no-bridge samples of this collection (R 123.49 A, pd 0.1268).
2. Per bridged sample, with R and pd fixed: fit I = c*P + B (B >= 0) in the
   normalization window q 0.033-0.12, where S ~ 1 is assumed.
3. S = (I - B) / (c*P), sigma_S = sigma / (c*P), on the full measured q grid.

Weights everywhere: dy = sqrt(sigma^2 + (rel_floor * I)^2), rel_floor 0.03.

Functions follow ``sasmodels_fit.py`` of the Pq debug report (sphere_iq,
form_factor, fit_joint, extract_sq). Citation: sasmodels
(https://github.com/SasView/sasmodels) and bumps (https://github.com/bumps/bumps),
as used by SasView (https://www.sasview.org).

Usage (defaults: --data is the parent folder SAXS_data_rt_Collection/,
--ref is reference/Silica_DOPC_SAXS.npy, --out is this folder; needs
sasmodels and bumps):
    python measured_sq.py [--data <dir with *.npy [q, I, sigma]>] [--ref <npy>] [--out <dir>]

See README.md in this folder for the decisions and how to use the output.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import bumps
import sasmodels
from bumps.fitters import fit as bumps_fit
from bumps.names import FitProblem
from sasmodels.bumps_model import Experiment, Model
from sasmodels.core import load_model
from sasmodels.data import Data1D
from sasmodels.direct_model import call_kernel

HERE = Path(__file__).resolve().parent
SPHERE = load_model("sphere")
PD_DEFAULTS = {"radius_pd_type": "gaussian", "radius_pd_n": 35, "radius_pd_nsigma": 3}
SLD, SLD_SOLVENT = 1.0, 0.0           # contrast is absorbed in ``scale``

REF_FILE = HERE / "reference" / "Silica_DOPC_SAXS.npy"   # silica + DOPC, [q, I, sigma]
REF_WINDOW = (0.015, 0.16)            # sphere fit of the reference
NORM_WINDOW = (0.033, 0.12)           # per-sample c and B (REPORT 5.15)
REL_FLOOR = 0.03

# usable as a file but flagged (REPORT 5.6): 1800 mm only, q <= 0.116, sigma/I 37 % at q 0.05
FLAGGED = {"chol_140_nacl_00_bridge_20": "1800 mm only, q <= 0.116, sigma/I ~37 % at q = 0.05"}


def load_iq(path):
    """(q, I, sigma) from a .npy [q, I, sigma]; drops non-finite or non-positive q, I; sorts by q."""
    arr = np.asarray(np.load(path), dtype=float)
    q, i, s = arr[:, 0], arr[:, 1], arr[:, 2]
    keep = np.isfinite(q) & np.isfinite(i) & np.isfinite(s) & (q > 0) & (i > 0) & (s > 0)
    order = np.argsort(q[keep])
    return q[keep][order], i[keep][order], s[keep][order]


def sphere_iq(q, radius, pd, scale=1.0, background=0.0):
    """sasmodels ``sphere`` intensity with Gaussian radius polydispersity."""
    q = np.asarray(q, dtype=float)
    kernel = SPHERE.make_kernel([q])
    pars = dict(scale=scale, background=background, sld=SLD, sld_solvent=SLD_SOLVENT,
                radius=radius, radius_pd=pd, **PD_DEFAULTS)
    return np.asarray(call_kernel(kernel, pars))


def form_factor(q, radius, pd):
    """``sphere_iq`` normalized to 1 at q -> 0 (no background)."""
    return sphere_iq(q, radius, pd) / sphere_iq(np.array([1e-6]), radius, pd)[0]


def fit_joint(curves, window, radius0=128.0, pd0=0.1, rel_floor=REL_FLOOR, fixed=None):
    """Joint bumps fit of ``scale_k * sphere(R, pd) + background_k`` over ``window``.

    ``curves``: list of (q, I, sigma). R and pd are shared; with
    ``fixed=(R, pd)`` only scale and background are fitted.
    """
    models, experiments = [], []
    for q, i, s in curves:
        m = (q >= window[0]) & (q <= window[1])
        dy = np.sqrt(s[m] ** 2 + (rel_floor * i[m]) ** 2)
        data = Data1D(x=q[m], y=i[m], dy=dy)
        r_ref, pd_ref = fixed if fixed else (radius0, pd0)
        scale0 = float(np.median(i[m] / sphere_iq(q[m], r_ref, pd_ref)))
        model = Model(SPHERE, scale=scale0, background=0.0, sld=SLD, sld_solvent=SLD_SOLVENT,
                      radius=r_ref, radius_pd=pd_ref, **PD_DEFAULTS)
        model.scale.range(0, np.inf)
        model.background.range(0, np.inf)
        models.append(model)
        experiments.append(Experiment(data=data, model=model))
    if fixed is None:
        models[0].radius.range(0.6 * radius0, 1.4 * radius0)
        models[0].radius_pd.range(0.01, 0.4)
        for m in models[1:]:
            m.radius = models[0].radius
            m.radius_pd = models[0].radius_pd
    problem = FitProblem(experiments)
    result = bumps_fit(problem, method="lm", steps=500, verbose=False)
    problem.setp(result.x)
    errors = dict(zip(problem.labels(), result.dx)) if result.dx is not None else {}
    # chi2_red from the residuals, the same value as FitProblem.chisq() in bumps >= 1.0
    # (in bumps 0.9.3 FitProblem(list) gives a MultiFitProblem whose chisq() fails)
    resid = np.concatenate([e.residuals() for e in experiments])
    chi2_red = float(np.sum(resid ** 2) / max(resid.size - len(result.x), 1))
    return {
        "window": [float(window[0]), float(window[1])],
        "radius_A": float(models[0].radius.value),
        "pd": float(models[0].radius_pd.value),
        "radius_err": float(errors.get("radius", np.nan)) if fixed is None else 0.0,
        "pd_err": float(errors.get("radius_pd", np.nan)) if fixed is None else 0.0,
        "scale": [float(m.scale.value) for m in models],
        "background": [float(m.background.value) for m in models],
        "chi2_red": chi2_red,
    }


def extract_sq(q, i, sigma, radius, pd, scale, background):
    """[q, S, sigma_S] with S = (I - B) / (scale * sphere(R, pd))."""
    denom = sphere_iq(q, radius, pd, scale=scale)
    return np.column_stack([q, (i - background) / denom, sigma / denom])


def normalize_one(q, i, s, radius, pd, window=NORM_WINDOW):
    """c and B of one sample with R, pd fixed; returns (c, B, chi2_red)."""
    f = fit_joint([(q, i, s)], window, fixed=(radius, pd))
    return f["scale"][0], f["background"][0], f["chi2_red"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent), help="folder with <name>.npy [q, I, sigma]")
    ap.add_argument("--ref", default=str(REF_FILE), help="reference curve for P(q), .npy [q, I, sigma]")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--ref-window", nargs=2, type=float, default=REF_WINDOW)
    ap.add_argument("--norm-window", nargs=2, type=float, default=NORM_WINDOW)
    args = ap.parse_args(argv)

    data, ref, out = Path(args.data), Path(args.ref), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    smp = [f for f in sorted(data.glob("*.npy")) if not f.stem.endswith("_bridge_00")]

    ff = fit_joint([load_iq(ref)], tuple(args.ref_window))
    R, PD = ff["radius_A"], ff["pd"]
    print(f"P(q): sphere fit of {ref.name} in q {args.ref_window}: "
          f"R = {R:.4f} +- {ff['radius_err']:.4f} A, pd = {PD:.5f} +- {ff['pd_err']:.5f}, "
          f"chi2_red = {ff['chi2_red']:.3f}")

    rows = {}
    for f in smp:
        q, i, s = load_iq(f)
        c, b, chi2 = normalize_one(q, i, s, R, PD, tuple(args.norm_window))
        np.save(out / f"{f.stem}_sq.npy", extract_sq(q, i, s, R, PD, c, b))
        rows[f.stem] = {"scale_c": c, "background_B": b, "chi2_red": chi2, "n_points": int(q.size),
                        "q_min": float(q.min()), "q_max": float(q.max()), "input_md5": md5(f),
                        "flag": FLAGGED.get(f.stem, "")}
        print(f"  {f.stem:30s} c = {c:9.3f}  B = {b:.4g}  chi2_red = {chi2:6.2f}  {FLAGGED.get(f.stem, '')}")

    meta = {
        "method": "S = (I - B)/(c P); P = sasmodels sphere, Gaussian pd (35 pts, 3 sigma), no smearing, "
                  "background 0; c, B fitted per sample with S = 1 in the normalization window; no r(q)",
        "versions": {"sasmodels": sasmodels.__version__, "bumps": bumps.__version__, "numpy": np.__version__},
        "rel_floor": REL_FLOOR,
        "formfactor": {"radius_A": R, "pd": PD, "radius_err": ff["radius_err"], "pd_err": ff["pd_err"],
                       "chi2_red": ff["chi2_red"], "window": ff["window"],
                       "reference": {"file": ref.name, "scale": ff["scale"][0],
                                     "background": ff["background"][0], "input_md5": md5(ref)}},
        "norm_window": list(args.norm_window),
        "samples": rows,
        "columns": ["q (1/A)", "S", "sigma_S"],
    }
    (out / "fit.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    main()
