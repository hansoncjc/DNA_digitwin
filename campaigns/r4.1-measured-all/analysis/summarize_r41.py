"""
Tables and figures for the R4.1 note (R4.1a: 16 targets, R4.1b: 18 targets).

Usage: python summarize_r41.py ROOT OUT_DIR

S(q) of one evaluation in the paper's grid: plot_r41_eval.py.

ROOT is the downloaded copy, read only:
  ROOT/4.1a/Optimization_Results/   bo_trajectory.csv, eval_XXX/d<i>/ (S(q), diagnostics,
                                    sim_params), eval_XXX/_jobs/ (summary.json), gp_log/
  ROOT/4.1b/Optimization_Results/   the same
  ROOT/r41_sacct.txt                optional: sacct -X -P (JobID, ..., Partition, State,
                                    Elapsed, ..., WorkDir) of the GPU jobs
Targets and loss settings are the repo's (r41_config: targets_config.json, targets/).
The per-target loss is recomputed with metrics.shift_rmse_loss and checked against
the stored diagnostics; the flat curve S = 1 on the target's q axis goes through the
same loss.

Writes to OUT_DIR:
  r41{a,b}_evals.csv       one row per evaluation: status, coefficients, total loss,
                           best so far, number of targets whose simulation has no peak
  r41{a,b}_targets.csv     one row per target at the best evaluation: mapped U0, n, m,
                           r0; loss, M4, shift term; q1 of both curves; dispersed flags;
                           flat S = 1 loss; share of the squared log error at q < 0.006
  r41_jobs.csv             GPU jobs per campaign and partition: count, states, GPU hours
  r41_summary.txt          the numbers quoted in the note
  r41_trajectory.png       total loss and coefficients against evaluation, a and b
  r41_coeff_scatter.png    total loss against each coefficient, a and b
  r41_loss_by_target.png   per-target loss: best of a, best of b, flat S = 1
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent))
import r41_config as config  # noqa: E402
from metrics import shift_rmse_loss  # noqa: E402

COEFFS = ["k", "A", "K_s", "a_m", "delta"]
LOW_Q = 0.006                       # lower end of peak_search_range: the window question
C_TGT, C_SIM, C_FLAT = "#E66A00", "#2CA02C", "0.5"
RUNS = {"a": "4.1a", "b": "4.1b"}


def read_trajectory(path):
    """One dict per (evaluation, target) row, with the block status."""
    rows, status, header = [], None, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("# Iteration"):
            parts = line[2:].split(",")
            status = "ok" if parts[1] == "total_loss" else parts[2]
            if status != "ok":
                rows.append({"iteration": int(parts[0].split()[1]), "status": status})
            continue
        if line.startswith("iteration,"):
            header = line.split(",")
            continue
        if not line or line.startswith("#") or header is None:
            continue
        rec = dict(zip(header, line.split(",")))
        rec["status"] = status
        rows.append(rec)
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("dataset_id", "status"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def eval_table(df, run):
    g = df.groupby("iteration")
    ev = g[COEFFS].first()
    ev["status"] = g["status"].first()
    ev["total_loss"] = g["loss"].sum(min_count=1).where(ev["status"] == "ok")
    ev["best_so_far"] = ev["total_loss"].cummin()
    ev = ev.reset_index().rename(columns={"iteration": "eval"})
    nopeak = []
    for e in ev["eval"]:
        n = 0
        for f in (run / f"eval_{e:03d}").glob("d*/shift_rmse_diagnostics.json"):
            d = json.loads(f.read_text())
            n += bool(d.get("dispersed_sim")) and not bool(d.get("dispersed_tgt"))
        nopeak.append(n)
    ev["n_sim_nopeak_tgt_peak"] = nopeak
    return ev


def target_curve(t):
    return np.load(config.TARGET_DIR / t["file"])[:, :2]


def loss_parts(tgt, sim):
    """Loss, diagnostics, q grid, and the share of the squared log error at q < LOW_Q."""
    loss, diag, grid, le, ls = shift_rmse_loss(tgt, sim, config.COMPARE_Q_RANGE,
                                               dict(config.METRIC_KWARGS))
    q = np.asarray(grid) * diag["x_scale_tgt"]
    r2 = (np.asarray(le) - np.asarray(ls)) ** 2
    low = float(r2[q < LOW_Q].sum() / r2.sum()) if r2.sum() > 0 else np.nan
    return loss, diag, q, 10 ** np.asarray(le), 10 ** np.asarray(ls), low


def target_table(run, best, targets, traj):
    rows, curves = [], {}
    for t in targets:
        d = run / f"eval_{best:03d}" / t["id"]
        tgt = target_curve(t)
        sim = np.load(d / "average_structure_factor.npy")[:, :2]
        loss, diag, q, st, ss, low = loss_parts(tgt, sim)
        stored = json.loads((d / "shift_rmse_diagnostics.json").read_text())["loss"]
        flat = np.c_[tgt[:, 0], np.ones(len(tgt))]
        floss, fdiag, *_, flow = loss_parts(tgt, flat)
        with open(d / f"sim_params_{t['id']}.csv") as fh:
            par = next(csv.DictReader(fh))
        rows.append({
            "id": t["id"], "L_bridge": t["L_bridge"], "C_anchor": t["C_anchor"],
            "C_NaCl": t["C_NaCl"], "U0": float(par["U0"]), "n": float(par["n"]),
            "m": float(par["m"]), "r0": float(par["r0"]),
            "loss": loss, "loss_stored": stored, "m4": diag["m4"], "shift": diag["shift_term"],
            "q1_tgt": diag["q1_tgt"], "q1_sim": diag["q1_sim"],
            "dispersed_tgt": diag["dispersed_tgt"], "dispersed_sim": diag["dispersed_sim"],
            "lowq_share": low, "flat_loss": floss, "flat_lowq_share": flow,
        })
        curves[t["id"]] = (q, st, ss)
    tab = pd.DataFrame(rows)
    tab["share_of_total"] = tab["loss"] / tab["loss"].sum()
    return tab, curves


def jobs_table(root, runs):
    """GPU jobs of the BO runs (slurm ids from every _jobs/**/summary.json) joined to sacct."""
    path = root / "r41_sacct.txt"
    if not path.exists():
        return None
    sa = pd.read_csv(path, sep="|", dtype=str)
    sa = sa[sa["JobName"].str.fullmatch(r"i\d+_d\d+", na=False)]

    def hours(s):
        m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", s)
        d, h, mi, se = (int(x) if x else 0 for x in m.groups())
        return d * 24 + h + mi / 60 + se / 3600

    sa["hours"] = sa["Elapsed"].map(hours)
    out = []
    for key, run in runs.items():
        ids = {}
        for f in run.glob("eval_*/_jobs/**/summary.json"):
            e = int(f.parts[len(run.parts)].split("_")[1])
            for j in json.loads(f.read_text())["jobs"]:
                if j.get("slurm_id"):
                    ids[str(j["slurm_id"])] = e
        sub = sa[sa["JobID"].isin(ids)].copy()
        sub["eval"] = sub["JobID"].map(ids)
        sub["campaign"] = key
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {k: root / v / "Optimization_Results" for k, v in RUNS.items()}
    lines, evs, tabs = [], {}, {}

    for key, run in runs.items():
        c = config.CAMPAIGNS[key]
        targets = config.targets(key)
        df = read_trajectory(run / "bo_trajectory.csv")
        ev = eval_table(df, run)
        ev.to_csv(out / f"r41{key}_evals.csv", index=False)
        ok = ev[ev["status"] == "ok"]
        best = int(ok.loc[ok["total_loss"].idxmin(), "eval"])
        tab, curves = target_table(run, best, targets, df)
        tab.to_csv(out / f"r41{key}_targets.csv", index=False)
        evs[key], tabs[key] = ev, (tab, curves, best)

        flat_total = tab["flat_loss"].sum()
        bnd = c["param_cfg"]
        b = ev.set_index("eval").loc[best]
        first = ok.loc[ok["total_loss"] <= 1.001 * b["total_loss"], "eval"].min()
        top = ok.nsmallest(10, "total_loss")
        lines += [
            f"== {c['name']} ({c['selection']}): {len(ev)} evaluations, {len(ok)} ok, "
            f"not ok: {ev.loc[ev['status'] != 'ok', ['eval', 'status']].values.tolist()}",
            f"best eval {best}: total {b['total_loss']:.4f} (mean per target "
            f"{b['total_loss'] / len(targets):.4f}); first reached at eval {first}; "
            f"recomputed {tab['loss'].sum():.4f}, max |recomputed - stored| "
            f"{(tab['loss'] - tab['loss_stored']).abs().max():.1e}",
            f"flat S = 1: total {flat_total:.4f}; evaluations below it: "
            f"{(ok['total_loss'] < flat_total).sum()} / {len(ok)}; best / flat "
            f"{b['total_loss'] / flat_total:.3f}",
            f"eval 0 (initial point): {ev.loc[ev['eval'] == 0, 'total_loss'].iloc[0]:.4f}; "
            f"median of ok: {ok['total_loss'].median():.4f}",
            "best coefficients (bounds; at a bound = within 2 % of the range):",
        ]
        for p in COEFFS:
            lo, hi = bnd[p]["bounds"]
            v = b[p]
            edge = "LOWER" if v - lo <= 0.02 * (hi - lo) else ("UPPER" if hi - v <= 0.02 * (hi - lo) else "")
            lines.append(f"  {p:6s} {v:8.4f}  [{lo}, {hi}]  init {bnd[p]['init']}  {edge}  "
                         f"top-10 range {top[p].min():.3f}-{top[p].max():.3f}")
        lines.append(f"top-10 totals: {', '.join(f'{x:.3f}' for x in top['total_loss'])} "
                     f"(evals {', '.join(str(int(x)) for x in top['eval'])})")
        tt = tab.sort_values("loss", ascending=False)
        lines.append("targets at the best eval, by loss (loss, share, M4, shift, flat, low-q share, "
                     "no peak in sim / tgt):")
        for _, r in tt.iterrows():
            lines.append(
                f"  {r['id']:>3s} L{int(r['L_bridge'])} C{int(r['C_anchor'])} N{int(r['C_NaCl'])}: "
                f"{r['loss']:.3f} {100 * r['share_of_total']:4.1f}%  M4 {r['m4']:.3f} shift "
                f"{r['shift']:.3f}  flat {r['flat_loss']:.3f}  lowq {100 * r['lowq_share']:.0f}%  "
                f"{'sim-nopeak' if r['dispersed_sim'] else ''} {'tgt-nopeak' if r['dispersed_tgt'] else ''}")
        lines.append(f"targets better than flat at the best eval: {(tab['loss'] < tab['flat_loss']).sum()}"
                     f" / {len(tab)}; median low-q share {100 * tab['lowq_share'].median():.0f}% "
                     f"(flat {100 * tab['flat_lowq_share'].median():.0f}%)")
        lines.append("")

    # a vs b on the 16 shared targets
    ta, tb = tabs["a"][0].set_index("id"), tabs["b"][0].set_index("id")
    common = ta.index.intersection(tb.index)
    lines.append(f"== a vs b on the {len(common)} shared targets: best a {ta.loc[common, 'loss'].sum():.4f}, "
                 f"best b {tb.loc[common, 'loss'].sum():.4f}, flat {ta.loc[common, 'flat_loss'].sum():.4f}; "
                 f"b's C_anchor 20 targets: "
                 + ", ".join(f"{i} {tb.loc[i, 'loss']:.3f} (flat {tb.loc[i, 'flat_loss']:.3f})"
                             for i in tb.index.difference(common)))

    # jobs
    jobs = jobs_table(root, runs)
    if jobs is not None:
        g = (jobs.groupby(["campaign", "Partition", "State"])
             .agg(n=("JobID", "size"), gpu_h=("hours", "sum")).reset_index())
        g.to_csv(out / "r41_jobs.csv", index=False)
        lines.append("== GPU jobs of the BO runs (sacct, joined on slurm ids of _jobs/**/summary.json)")
        for key in runs:
            j = jobs[jobs["campaign"] == key]
            bad = evs[key].loc[evs[key]["status"] != "ok", "eval"].tolist()
            done = j[j["State"] == "COMPLETED"]["hours"]
            lines.append(
                f"  {key}: {len(j)} jobs, {j['hours'].sum():.0f} GPU h; completed {len(done)}, "
                f"median {60 * done.median():.1f} min, max {60 * done.max():.1f} min; "
                f"by partition {j.groupby('Partition')['eval'].agg(['min', 'max', 'size']).to_dict('index')}; "
                f"states {j['State'].value_counts().to_dict()}; GPU h in abandoned evals {bad}: "
                f"{j[j['eval'].isin(bad)]['hours'].sum():.1f}")
        lines.append(g.to_string(index=False))

    # figures across a and b
    fig, axs = plt.subplots(1 + len(COEFFS), 2, figsize=(12, 12), sharex=True)
    for col, key in enumerate(runs):
        ev, c = evs[key], config.CAMPAIGNS[key]
        ok = ev[ev["status"] == "ok"]
        flat = tabs[key][0]["flat_loss"].sum()
        ax = axs[0, col]
        ax.plot(ok["eval"], ok["total_loss"], "o", ms=3, color="0.45", label="total loss")
        ax.plot(ok["eval"], ok["best_so_far"], "-", color="C3", label="best so far")
        ax.axhline(flat, color="k", ls="--", lw=0.8, label=f"flat S = 1 ({flat:.2f})")
        for e in ev.loc[ev["status"] != "ok", "eval"]:
            ax.axvline(e, color="C1", lw=0.6, alpha=0.6)
        ax.set_yscale("log")
        ax.set_title(f"{c['name']}: {len(config.targets(key))} targets "
                     f"(orange lines: abandoned)", fontsize=10)
        ax.legend(fontsize=8)
        for r, p in enumerate(COEFFS, start=1):
            axs[r, col].plot(ok["eval"], ok[p], "o", ms=3, color="C0")
            axs[r, col].set_ylim(*c["param_cfg"][p]["bounds"])
            axs[r, col].set_ylabel(p)
        axs[-1, col].set_xlabel("evaluation")
    fig.tight_layout()
    fig.savefig(out / "r41_trajectory.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, len(COEFFS), figsize=(16, 6.5), sharey="row")
    for row, key in enumerate(runs):
        ev, c = evs[key], config.CAMPAIGNS[key]
        ok = ev[ev["status"] == "ok"]
        best = tabs[key][2]
        for col, p in enumerate(COEFFS):
            ax = axs[row, col]
            sc = ax.scatter(ok[p], ok["total_loss"], c=ok["eval"], s=12, cmap="viridis")
            b = ok[ok["eval"] == best]
            ax.scatter(b[p], b["total_loss"], s=80, facecolors="none", edgecolors="C3")
            ax.set_xlim(*c["param_cfg"][p]["bounds"])
            ax.set_yscale("log")
            ax.set_xlabel(p)
        axs[row, 0].set_ylabel(f"{c['name']} total loss")
    fig.colorbar(sc, ax=axs, label="evaluation", shrink=0.8)
    fig.savefig(out / "r41_coeff_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    order = list(tb.index)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.bar(x - 0.27, [ta.loc[i, "loss"] if i in ta.index else np.nan for i in order], 0.27,
           color=C_SIM, alpha=0.6, label=f"R4.1a best (eval {tabs['a'][2]})")
    ax.bar(x, tb.loc[order, "loss"], 0.27, color=C_SIM, label=f"R4.1b best (eval {tabs['b'][2]})")
    ax.bar(x + 0.27, tb.loc[order, "flat_loss"], 0.27, color=C_FLAT, label="flat S = 1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\nL{int(tb.loc[i, 'L_bridge'])} C{int(tb.loc[i, 'C_anchor'])}\n"
                        f"{int(tb.loc[i, 'C_NaCl'])} mM" for i in order], fontsize=8)
    ax.set_ylabel("loss per target")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "r41_loss_by_target.png", dpi=150)
    plt.close(fig)

    text = "\n".join(lines) + "\n"
    (out / "r41_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
