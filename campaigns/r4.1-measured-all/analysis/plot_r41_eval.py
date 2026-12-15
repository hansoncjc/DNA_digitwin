"""R4.1a / R4.1b: simulated vs measured S(q) of one evaluation, laid out like Chiang et al. 2025's grid.

Usage: python plot_r41_eval.py <eval_dir> <run label> <out prefix>
  eval_dir: e.g. ~/Desktop/R4.1/4.1a/eval_034 (read only)

Per target d<i> (index in targets_config.json): target = Sq_measured/targets/<file>, simulated =
<eval_dir>/d<i>/average_structure_factor.npy; the loss is recomputed with metrics.shift_rmse_loss and the
settings of targets_config.json (load_config), and checked against <eval_dir>/d<i>/shift_rmse_diagnostics.json.
Curves drawn are the ones the loss compares (resampled, in the comparison window), on the target's q axis:
when both curves have a first peak, the simulated q is scaled by q1_tgt / q1_sim (as in the loss).
Fig. A: 4 x 5 grid (rows C_anchor 140, 100, 60, 20 top to bottom; columns NaCl 0-40 mM), L_bridge 20 bp only,
cells without a target left empty. Fig. B: L_bridge 40 and 80 bp (C_anchor 100, 10 mM), one column, two rows.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from measured_scattering_processing import load_config  # noqa: E402
from metrics import shift_rmse_loss  # noqa: E402

CFG_PATH = REPO / "Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/targets_config.json"
CFG = load_config(CFG_PATH)
TDIR = CFG_PATH.parent / "targets"
C_TGT, C_SIM = "#E66A00", "#2CA02C"     # target orange, trained (mapping) green: user's colour scheme
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.linewidth": 0.8})

eval_dir, label, prefix = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rows, log = {}, []
for i, t in enumerate(CFG["targets"]):
    d = eval_dir / f"d{i}"
    if not d.is_dir():
        continue
    tgt = np.load(TDIR / t["file"])[:, :2]
    sim = np.load(d / "average_structure_factor.npy")[:, :2]
    loss, diag, grid, le, ls = shift_rmse_loss(tgt, sim, tuple(CFG["compare_q_range"]), CFG["metric_kwargs"])
    stored = json.loads((d / "shift_rmse_diagnostics.json").read_text())
    with open(d / f"sim_params_d{i}.csv") as fh:
        par = next(csv.DictReader(fh))
    rows[i] = dict(t=t, loss=loss, diag=diag, q=grid * diag["x_scale_tgt"], st=10 ** le, ss=10 ** ls, par=par,
                   dl=abs(loss - stored["loss"]))
    log.append(f"d{i} {t['name']}: L {loss:.4f} (M4 {diag['m4']:.4f}, shift {diag['shift_term']:.4f}), stored "
               f"{stored['loss']:.4f}, |diff| {rows[i]['dl']:.1e}; disp tgt {diag['dispersed_tgt']} sim "
               f"{diag['dispersed_sim']}; q1 ratio {diag['q1_ratio']}; U0 {float(par['U0']):.3f} r0 {float(par['r0']):.3f}")
p0 = next(iter(rows.values()))["par"]
total = sum(r["loss"] for r in rows.values())
head = (f"{label}, eval {int(p0['eval_id'])}: {len(rows)} targets, total loss {total:.3f} (sum, weights 1); "
        f"k {float(p0['k']):.3f}, A {float(p0['A']):.3f}, K_s {float(p0['K_s']):.4f}, a_m {float(p0['a_m']):.3f}, "
        f"delta {float(p0['delta']):.3f}; max |recomputed - stored| {max(r['dl'] for r in rows.values()):.1e}")
log.insert(0, head)
print("\n".join(log))

allq = np.concatenate([r["q"] for r in rows.values()])
alls = np.concatenate([np.r_[r["st"], r["ss"]] for r in rows.values()])
XL = (0.002, 0.1)
YL = (0.04, 10.0)
print(f"plotted q {allq.min():.4f}-{allq.max():.4f}, S {alls.min():.3f}-{alls.max():.3f}")


def panel(ax, r):
    ax.plot(r["q"], r["st"], "o", ms=2.2, mfc=C_TGT, mec="none", alpha=0.75, zorder=2)
    ax.plot(r["q"], r["ss"], "-", color=C_SIM, lw=1.8, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*XL); ax.set_ylim(*YL)
    dg = r["diag"]
    note = f"L {r['loss']:.2f}"
    if dg["dispersed_sim"] and not dg["dispersed_tgt"]:
        note += "\nsim: no peak"
    elif dg["dispersed_tgt"] and not dg["dispersed_sim"]:
        note += "\ntarget: no peak"
    ax.text(0.96, 0.05, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=12.5)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=11.5)


def legend(fig, y, ncol=2, fs=12.5):
    h = [Line2D([], [], ls="none", marker="o", ms=6, mfc=C_TGT, mec="none", label="Measured S(q) (target)"),
         Line2D([], [], color=C_SIM, lw=2.2, label="Simulated S(q), trained mapping")]
    fig.legend(handles=h, loc="upper center", ncol=ncol, frameon=False, fontsize=fs, bbox_to_anchor=(0.5, y))


# ---------------------------------------------------------------- Fig. A: 4 x 5 grid, 20 bp
CH, NA = (140, 100, 60, 20), (0, 10, 20, 30, 40)
fig, axs = plt.subplots(4, 5, figsize=(11.0, 8.4), sharex=True, sharey=True)
for a, c in enumerate(CH):
    for b, n in enumerate(NA):
        ax = axs[a, b]
        hit = [r for r in rows.values() if r["t"]["L_bridge"] == 20 and r["t"]["C_anchor"] == c and r["t"]["C_NaCl"] == n]
        if hit:
            panel(ax, hit[0])
        else:
            ax.set_axis_off()
for a, c in enumerate(CH):
    axs[a, 0].annotate(f"{c}", xy=(-0.42, 0.5), xycoords="axes fraction", ha="center", va="center", fontsize=17)
for b, n in enumerate(NA):
    axs[-1, b].annotate(f"{n}", xy=(0.5, -0.42), xycoords="axes fraction", ha="center", va="center", fontsize=17)
fig.text(0.012, 0.47, "DNA molecules / particle (C$_{anchor}$)", rotation=90, ha="left", va="center", fontsize=15)
fig.text(0.53, 0.012, "NaCl (mM)", ha="center", va="bottom", fontsize=15)
# axis labels on visible panels only (empty cells have none)
for a in range(4):          # y labels on the leftmost visible panel of each row
    vis = [b for b in range(5) if axs[a, b].axison]
    for b in vis:
        axs[a, b].tick_params(labelleft=(b == vis[0]))
for b in range(5):          # x labels on the lowest visible panel of each column
    vis = [a for a in range(4) if axs[a, b].axison]
    for a in vis:
        axs[a, b].tick_params(labelbottom=(a == vis[-1]))
legend(fig, 0.995)
fig.text(0.99, 0.012, "each panel: S(q) vs q ($\\mathrm{\\AA^{-1}}$), log-log", ha="right", va="bottom", fontsize=11, color="0.3")
fig.tight_layout(rect=(0.04, 0.035, 1, 0.955), h_pad=0.9, w_pad=0.5)
fig.savefig(f"{prefix}_grid20.png", dpi=250)
plt.close(fig)

# ---------------------------------------------------------------- Fig. B: 40 and 80 bp
fig, axs = plt.subplots(2, 1, figsize=(3.4, 6.4), sharex=True, sharey=True)
for ax, L in zip(axs, (40, 80)):
    hit = [r for r in rows.values() if r["t"]["L_bridge"] == L]
    panel(ax, hit[0])
    ax.set_title(f"{L} bp (C$_{{anchor}}$ 100, 10 mM)", fontsize=11.5, pad=6)
    ax.set_ylabel("S(q)", fontsize=13)
    ax.tick_params(labelleft=True)
axs[-1].set_xlabel(r"$q$ ($\mathrm{\AA^{-1}}$)", fontsize=13)
legend(fig, 1.0, ncol=1, fs=11)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{prefix}_bridge40_80.png", dpi=250)
plt.close(fig)

Path(f"{prefix}_log.txt").write_text("\n".join(log) + "\n")
