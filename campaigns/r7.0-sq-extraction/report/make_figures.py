"""
Figures and numbers for REPORT.md that are not already written by
sq_extraction.py (2026-11-30). Reads only files in the repository:

- fig1_current_extraction_r4.png: S(q) of the six R4 curves as the BO
  objective builds it today, with the form-factor file.
- fig2_dispersed_controls.png: the 20 unbridged samples, each with its own
  sphere fit; 17 are flat (dispersed), chol 20 at 20-40 mM are aggregated.
- fig3_divisor_comparison.png: mean S over the 25 non-reference samples for
  four divisors, and the empirical correction.
- fig4_paper_figA_vs_file.png: the digitized model line of the paper's
  panel A against the form-factor file.
- report_numbers.json: the numbers quoted in REPORT.md from these figures.

Run from the repository root:

    python campaigns/r7.0-sq-extraction/report/make_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
REPO = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN))
import sq_extraction as sx  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FF_FILE = REPO / "formfactors" / "sasmodels_sphere_fit.txt"
R4_DATA = REPO / "campaigns" / "r4-measured" / "data"
COLLECTION = REPO / "Experimental_Data" / "Huat" / "SAXS_data_rt_Collection"
AGGREGATED = ("chol_020_nacl_20_bridge_00", "chol_020_nacl_30_bridge_00", "chol_020_nacl_40_bridge_00")
R_REF, PD_REF = 123.4908, 0.12684           # joint fit to the 17 dispersed samples (out/reference)
R_FILE, PD_FILE = 134.21, 0.100             # the form-factor file
FIG = HERE / "figures"


def reference_and_samples():
    files = sorted(COLLECTION.glob("*.npy"))
    ref = [f for f in files if f.stem.endswith("bridge_00") and f.stem not in AGGREGATED]
    smp = [f for f in files if f not in ref]
    return ref, smp


def fig1_current_extraction():
    files = sorted(R4_DATA.glob("*.npy"))
    ff = np.loadtxt(FF_FILE, skiprows=1)
    q_min_file = sx.first_ff_minimum(R_FILE, PD_FILE)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    rows = []
    for ax, f in zip(axes.flat, files):
        q, i, s = sx.load_iq(f)
        sq = sx.old_extraction(q, i, FF_FILE, 200)
        mg = sx.find_merge(q)
        ax.plot(sq[:, 0], sq[:, 1], ".", ms=2.5, color="0.45", label="S(q), current extraction")
        ax.plot(sq[:, 0], savgol_filter(sq[:, 1], 7, 2), "k-", lw=1)
        ax.axhline(1, color="0.5", ls=":")
        ax.axvline(q_min_file, color="g", ls="--", lw=1, label="first minimum of the form-factor file")
        if mg:
            ax.axvline(mg["q_merge"], color="orange", lw=1.2, label="merge of the two distances")
        ax2 = ax.twinx()
        ax2.loglog(ff[:, 0], ff[:, 1], "g-", alpha=0.35)
        ax2.set_yticks([])
        ax.set_xscale("log")
        ax.set_xlim(sq[0, 0], sq[-1, 0])
        ax.set_ylim(0.2, 2.4)
        ax.set_title(f.stem, fontsize=10)
        p1 = sx.smoothed_max(sq[:, 0], sq[:, 1], (0.006, 0.02))[0]
        p2 = sx.smoothed_max(sq[:, 0], sq[:, 1], (0.02, q_min_file))[0]
        rows.append({"file": f.stem, "peak1": p1, "group2": p2})
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("q (A$^{-1}$)")
    fig.suptitle("Current extraction (scattering.extract_exp_sq, trim_tail 200): S = I / P_file, "
                 "P scaled in q 0.02-0.03; green: form-factor file (log scale, right)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_current_extraction_r4.png", dpi=100)
    plt.close(fig)
    return rows


def fig2_dispersed_controls():
    files = sorted(COLLECTION.glob("*_bridge_00.npy"))
    fig, axes = plt.subplots(4, 5, figsize=(22, 14), sharey=True)
    rows = []
    for ax, f in zip(axes.flat, files):
        q, i, s = sx.load_iq(f)
        w = (0.015, min(0.16, float(q.max())))
        fit = sx.fit_formfactor_joint([(q, i, s)], w, 128.0, 0.1)
        sq = sx.extract_sq(q, i, s, fit["radius_A"], fit["pd"], fit["scale"][0], fit["background"][0])
        agg = f.stem in AGGREGATED
        ax.plot(q, sq[:, 1], ".", ms=2, color="0.65")
        ax.plot(q, savgol_filter(sq[:, 1], 11, 2), "-", color="tab:red" if agg else "tab:blue", lw=1.2)
        ax.axhline(1, color="k", ls=":")
        ax.axvspan(*w, color="b", alpha=0.05)
        ax.set_xscale("log")
        ax.set_xlim(0.002, 0.2)
        ax.set_ylim(0, 2.5)
        ax.set_title(f"{f.stem}{'  (aggregated)' if agg else ''}\nR={fit['radius_A']:.1f} A, "
                     f"pd={fit['pd']:.3f}, chi2={fit['chi2_red']:.1f}", fontsize=9)
        lo = np.median(sq[(q > 0.004) & (q < 0.012), 1])
        mid = np.median(sq[(q > 0.012) & (q < 0.03), 1])
        rows.append({"file": f.stem, "radius_A": fit["radius_A"], "pd": fit["pd"], "chi2_red": fit["chi2_red"],
                     "S_0.004_0.012": float(lo), "S_0.012_0.03": float(mid), "aggregated": agg})
    fig.suptitle("Unbridged samples: S = (I - B)/(c P), sphere R, pd, c, B fitted per file in the shaded window "
                 "(blue: dispersed, used as reference; red: aggregated, left out)")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_dispersed_controls.png", dpi=80)
    plt.close(fig)
    return rows


def fig3_divisor_comparison():
    ref, smp = reference_and_samples()
    curves = [sx.load_iq(f) for f in smp]
    arr = np.load(CAMPAIGN / "out" / "reference" / "ff_correction.npy")
    corr = (arr[:, 0], arr[:, 1])
    divisors = {
        "current extraction (file as is)": None,
        f"sphere {R_FILE} A / {PD_FILE} (file, no background)": (R_FILE, PD_FILE, None),
        f"sphere {R_REF:.1f} A / {PD_REF:.3f} (dispersed samples)": (R_REF, PD_REF, None),
        "same sphere x empirical correction": (R_REF, PD_REF, corr),
    }
    grid = np.arange(0.006, 0.12, 2.5e-4)
    out = {}
    fig, ax = plt.subplots(2, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for name, d in divisors.items():
        if d is None:
            sqs = [sx.old_extraction(q, i, FF_FILE, 200) for q, i, _ in curves]
        else:
            fit = sx.fit_formfactor_joint(curves, sx.DEFAULT_FIT_WINDOW, d[0], d[1], fixed=True, correction=d[2])
            sqs = [sx.extract_sq(q, i, s, d[0], d[1], c, b, d[2])
                   for (q, i, s), c, b in zip(curves, fit["scale"], fit["background"])]
        rms = sx.mean_s_artifact(sqs)[0]
        tails = [sx.window_mean(x[:, 0], x[:, 1], (0.06, 0.075)) for x, f in zip(sqs, smp)
                 if f.stem != "chol_140_nacl_00_bridge_20"]
        prof = np.full((len(sqs), grid.size), np.nan)
        for k, x in enumerate(sqs):
            ok = (grid >= x[0, 0]) & (grid <= x[-1, 0])
            prof[k, ok] = np.interp(grid[ok], x[:, 0], savgol_filter(x[:, 1], 7, 2))
        n_cov = np.isfinite(prof).sum(axis=0)
        mean = np.where(n_cov > 0, np.nansum(prof, axis=0) / np.maximum(n_cov, 1), np.nan)
        ax[0].plot(grid, mean, lw=1.6, label=f"{name}: rms {rms:.3f}")
        out[name] = {"artifact_rms_0.026_0.045": rms, "tail_min": float(np.nanmin(tails)),
                     "tail_max": float(np.nanmax(tails))}
    ax[0].axhline(1, color="k", ls=":")
    ax[0].axvspan(0.026, 0.045, color="0.85", alpha=0.5, label="band of the artifact measure")
    ax[0].set_ylabel("mean S over 25 samples")
    ax[0].set_ylim(0.3, 1.9)
    ax[0].legend(fontsize=8, loc="upper right")
    ok = np.isfinite(arr[:, 2])
    ax[1].errorbar(arr[ok, 0], arr[ok, 2], arr[ok, 3], fmt=".", ms=2, lw=0.5, color="0.6",
                   label="weighted mean of (I - B)/(c P_sphere), 17 dispersed samples")
    ax[1].plot(arr[:, 0], arr[:, 1], "r-", label="correction used (q 0.015-0.075)")
    ax[1].axhline(1, color="k", ls=":")
    ax[1].set_ylim(0.6, 1.7)
    ax[1].set_ylabel("r(q) = P / P_sphere")
    ax[1].set_xlabel("q (A$^{-1}$)")
    ax[1].set_xscale("log")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_divisor_comparison.png", dpi=100)
    plt.close(fig)
    return out


def _smeared(q, radius, pd, dq_rel=0.0, dq_const=0.0, nk=31):
    s = np.sqrt((dq_rel * q / 2.3548) ** 2 + (dq_const / 2.3548) ** 2)
    u = np.linspace(-3.5, 3.5, nk)
    w = np.exp(-0.5 * u ** 2)
    w /= w.sum()
    qq = np.clip(q[:, None] + s[:, None] * u[None, :], 1e-5, None)
    return (sx.sphere_pd(qq.ravel(), radius, pd).reshape(qq.shape) * w).sum(1)


def fig4_paper_figure():
    qa, ia = np.loadtxt(HERE / "data" / "figA_black_line_digitized.csv", delimiter=",").T
    ff = np.loadtxt(FF_FILE, skiprows=1)
    qf, yf = ff.T
    m = (qa >= qf.min()) & (qa <= qf.max())
    lf = np.interp(np.log(qa[m]), np.log(qf), np.log(yf))
    k = float(np.exp(np.median(np.log(ia[m]) - lf)))
    d_file = np.log10(ia[m]) - (lf + np.log(k)) / np.log(10)

    def fit(model, p0, lb, ub):
        f = least_squares(lambda p: np.log10(model(p)) - np.log10(ia), p0, bounds=(lb, ub))
        return f.x, float(np.sqrt(np.mean(f.fun ** 2)))

    free, rms_free = fit(lambda p: np.exp(p[2]) * sx.sphere_pd(qa, p[0], p[1]),
                         [131, 0.11, np.log(10)], [100, 0.01, -10], [160, 0.3, 10])
    rel, rms_rel = fit(lambda p: np.exp(p[0]) * _smeared(qa, R_FILE, PD_FILE, dq_rel=p[1]),
                       [np.log(10), 0.1], [-10, 0], [10, 0.5])
    const, rms_const = fit(lambda p: np.exp(p[0]) * _smeared(qa, R_FILE, PD_FILE, dq_const=p[1]),
                           [np.log(10), 1e-3], [-10, 0], [10, 0.01])
    nobkg, rms_nobkg = fit(lambda p: np.exp(p[0]) * sx.sphere_pd(qa, R_FILE, PD_FILE), [np.log(10)], [-10], [10])

    qd = np.linspace(0.02, 0.1, 6000)
    e_file = sx.iq4_extrema(qd, sx.sphere_pd(qd, R_FILE, PD_FILE), R_FILE)
    e_line = sx.iq4_extrema(qa, ia, R_FILE, smooth=7)
    ref, _ = reference_and_samples()
    e_ref = np.median([[sx.iq4_extrema(*sx.load_iq(f)[:2], R_FILE)[n] / e_file[n] for n in e_file] for f in ref], 0)

    qq = np.geomspace(0.0025, 0.45, 600)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    ax[0].loglog(qa, ia, "k.", ms=3, label="digitized model line, panel A")
    ax[0].loglog(qf, yf * k, "r-", lw=1.3, label="sasmodels_sphere_fit.txt (one scale factor)")
    ax[0].loglog(qq, k * 16.809 * sx.sphere_pd(qq, R_FILE, PD_FILE), "b--", lw=1,
                 label="same sphere without the 0.001 background")
    ax[0].set_xlabel("q (A$^{-1}$)")
    ax[0].set_ylabel("I (arb. units of panel A)")
    ax[0].legend(fontsize=8)
    models = {
        f"file sphere, no background (rms {rms_nobkg:.3f})": np.exp(nobkg[0]) * sx.sphere_pd(qa, R_FILE, PD_FILE),
        f"file sphere + {100 * rel[1]:.1f} % dq/q smearing (rms {rms_rel:.3f})":
            np.exp(rel[0]) * _smeared(qa, R_FILE, PD_FILE, dq_rel=rel[1]),
        f"free sphere R={free[0]:.1f} A, pd={free[1]:.3f} (rms {rms_free:.3f})":
            np.exp(free[2]) * sx.sphere_pd(qa, free[0], free[1]),
    }
    for name, y in models.items():
        ax[1].semilogx(qa, np.log10(ia / y), ".", ms=2.5, label=name)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].axhspan(-0.015, 0.015, color="0.85", label="+-1 pixel")
    ax[1].set_ylim(-0.2, 0.2)
    ax[1].set_xlabel("q (A$^{-1}$)")
    ax[1].set_ylabel("log10(line / model)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_paper_figA_vs_file.png", dpi=100)
    plt.close(fig)
    at = {}
    for q in (0.1, 0.2, 0.3, 0.4):
        at[str(q)] = {"line": float(np.exp(np.interp(np.log(q), np.log(qa), np.log(ia)))),
                      "file_with_background": float(k * (16.809 * sx.sphere_pd(np.array([q]), R_FILE, PD_FILE)[0]
                                                         + 1e-3))}
    return {
        "file_scale": k, "file_as_is_rms_dex": float(np.sqrt(np.mean(d_file ** 2))),
        "file_as_is_max_dex": float(np.abs(d_file).max()),
        "no_background_rms_dex": rms_nobkg,
        "free_fit": {"radius_A": float(free[0]), "pd": float(free[1]), "rms_dex": rms_free},
        "file_plus_dq_over_q": {"dq_over_q_fwhm": float(rel[1]), "rms_dex": rms_rel},
        "file_plus_const_dq": {"dq_fwhm": float(const[1]), "rms_dex": rms_const},
        "extrema_ratio_to_file": {"line": {n: e_line[n] / e_file[n] for n in e_file},
                                  "dispersed_17_median": dict(zip(e_file, map(float, e_ref)))},
        "intensity_at_q": at,
    }


def main():
    FIG.mkdir(exist_ok=True)
    numbers = {
        "fig1_r4_current": fig1_current_extraction(),
        "fig2_unbridged": fig2_dispersed_controls(),
        "fig3_divisors": fig3_divisor_comparison(),
        "fig4_paper_figA": fig4_paper_figure(),
    }
    with open(HERE / "data" / "report_numbers.json", "w") as fh:
        json.dump(numbers, fh, indent=2)
    print(json.dumps({k: numbers[k] for k in ("fig3_divisors", "fig4_paper_figA")}, indent=2))


if __name__ == "__main__":
    main()
