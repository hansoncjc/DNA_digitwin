"""
R4.1 driver: BO over the physics-based mapping coefficients against the
measured targets of TIMELINE 2.6 and 2.11, one GPU job per target per evaluation.

    python run_r41.py --campaign a --out OUT_ROOT --check-only   # startup checks, no BO
    python run_r41.py --campaign a --out OUT_ROOT [--max-evals N]
    python run_r41.py --campaign b --out OUT_SMOKE --smoke --steps 200000

Campaigns, targets and settings: ``r41_config``. Every start first runs the
startup checks and stops on any failure:
  - each target file exists and has the md5 of ``targets/targets.json``;
  - first peak of each target under the loss settings of the JSON (every peak
    setting, ``peak_prominence`` included); a dispersed target is reported, a
    peaked one without a finite q1 fails;
  - the initial point maps every target inside ``check_mapped_params``, and so
    does the whole search box (fraction 1.0 on a Sobol sample).
The results go to OUT_ROOT/r41_startup_checks.json.

Resumes from OUT_ROOT/bo_trajectory.csv when it exists (run_bo_resumable):
resubmit the same command. One master per OUT_ROOT: nothing stops a second
one (TIMELINE 1.2), so every campaign needs its own OUT_ROOT.

Cluster settings come from the command line or the environment (defaults:
the campaign's partition and the klone paths); see run_r41.sbatch.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import r41_config as config  # noqa: E402


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def git_head():
    """HEAD commit, with "-dirty" if tracked files differ from it."""
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            text=True).strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return None


def build_datasets(rows, target_dir):
    from datasets import Dataset, ExperimentalParams, SimulationParams

    return [
        Dataset(
            id=t["id"],
            exp_path=Path(target_dir) / t["file"],
            exp=ExperimentalParams(L_bridge=t["L_bridge"], C_anchor=t["C_anchor"],
                                   C_NaCl=t["C_NaCl"]),
            sim=SimulationParams(density=config.DENSITY),
            datatype=config.DATATYPE,
        )
        for t in rows
    ]


def box_fraction(param_cfg, t, n=4096, seed=0):
    """Fraction of a Sobol sample of the search box that maps target ``t`` inside the limits."""
    import torch
    from datasets import check_mapped_params, physics_map

    names = list(param_cfg)
    lo = torch.tensor([param_cfg[k]["bounds"][0] for k in names], dtype=torch.float64)
    hi = torch.tensor([param_cfg[k]["bounds"][1] for k in names], dtype=torch.float64)
    X = lo + (hi - lo) * torch.quasirandom.SobolEngine(len(names), scramble=True, seed=seed).draw(
        n, dtype=torch.float64)
    ok = 0
    for x in X:
        p = physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **dict(zip(names, x.tolist())))
        try:
            check_mapped_params(p["U0"], p["n"], p["m"])
            ok += 1
        except ValueError:
            pass
    return ok / n


def startup_checks(campaign, rows, datasets, out_root, n_box=4096):
    """Run the checks of the module docstring; raise SystemExit on any failure."""
    from datasets import check_mapped_params, physics_map
    from metrics import detect_first_peak, shift_rmse_params

    c = config.CAMPAIGNS[campaign]
    p = shift_rmse_params(config.METRIC_KWARGS)
    init = {k: v["init"] for k, v in c["param_cfg"].items()}
    report = {
        "campaign": c["name"], "selection": c["selection"], "git_head": git_head(),
        "targets_config": str(config.TARGETS_CONFIG.relative_to(config.REPO)),
        "datatype": config.DATATYPE, "trim_tail": config.TRIM_TAIL, "metric": config.METRIC,
        "metric_kwargs": config.METRIC_KWARGS, "compare_q_range": list(config.COMPARE_Q_RANGE),
        "param_cfg": c["param_cfg"], "initial_point": init, "bo_seed": config.BO_SEED,
        "targets": [],
    }
    problems = []
    print(f"[r41] {c['name']}: {len(rows)} targets ({c['selection']}); git {report['git_head']}")
    print(f"[r41] {config.METRIC} {config.METRIC_KWARGS}; compare_q_range {config.COMPARE_Q_RANGE}")
    print(f"[r41] A {c['param_cfg']['A']}")
    for t, ds in zip(rows, datasets):
        row = {k: t[k] for k in ("id", "name", "file", "L_bridge", "C_anchor", "C_NaCl")}
        if not ds.exp_path.exists():
            problems.append(f"{t['id']} {t['name']}: missing {ds.exp_path}")
            report["targets"].append(row)
            continue
        row["md5"] = md5(ds.exp_path)
        if row["md5"] != t["md5"]:
            problems.append(f"{t['id']} {t['name']}: md5 {row['md5']} != targets.json {t['md5']}")
        sq = np.asarray(ds.load_exp_curve(trim_tail=config.TRIM_TAIL), dtype=float)
        pk = detect_first_peak(sq, search_range=p["peak_search_range"],
                               prominence_frac=p["prominence_frac"],
                               dispersed_delta=p["dispersed_delta"],
                               peak_prominence=p["peak_prominence"])
        row.update({"n_points": int(sq.shape[0]), "q_first": float(sq[0, 0]),
                    "q_last": float(sq[-1, 0]), "dispersed": bool(pk.dispersed),
                    "q1": None if not np.isfinite(pk.q1) else float(pk.q1),
                    "n_peaks_found": int(pk.n_peaks_found)})
        if not pk.dispersed and not np.isfinite(pk.q1):
            problems.append(f"{t['id']} {t['name']}: no first peak in {p['peak_search_range']}")
        m = physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **init)
        row["init_mapped"] = m
        try:
            check_mapped_params(m["U0"], m["n"], m["m"])
        except ValueError as exc:
            problems.append(f"{t['id']} {t['name']}: initial point {exc}")
        row["box_fraction_inside_limits"] = box_fraction(c["param_cfg"], t, n=n_box)
        if row["box_fraction_inside_limits"] < 1.0:
            problems.append(f"{t['id']} {t['name']}: only "
                            f"{100 * row['box_fraction_inside_limits']:.1f} % of the box maps "
                            "inside the limits")
        report["targets"].append(row)
        q1 = "dispersed" if pk.dispersed else f"q1 {pk.q1:.5f}"
        print(f"[r41] {t['id']:>3} {t['name']}: {row['n_points']} pts "
              f"q {row['q_first']:.4f}-{row['q_last']:.4f}, {q1}; init U0 {m['U0']:.3f} "
              f"r0 {m['r0']:.3f} n {m['n']:.3f} m {m['m']:.3f}; "
              f"box inside limits {100 * row['box_fraction_inside_limits']:.0f} %")
    report["problems"] = problems
    os.makedirs(out_root, exist_ok=True)
    Path(out_root, "r41_startup_checks.json").write_text(json.dumps(report, indent=2))
    if problems:
        raise SystemExit("[r41] startup checks failed:\n  " + "\n  ".join(problems))
    print("[r41] startup checks passed")


def parallel_cfg(a):
    return {
        "partition": a.partition,
        "account": a.account,
        "gpus": 1,
        "mem": a.mem,
        "time": a.job_time,
        "module_loads": [m for m in a.modules.split(",") if m],
        "venv_activate": a.venv,
        "code_root": str(REPO),
        "mc_dfm_root": a.mc_dfm_root,
        "poll_interval": 30.0,
        "max_wait": a.max_wait_h * 3600,
        "max_job_retries": a.max_job_retries,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, choices=sorted(config.CAMPAIGNS))
    ap.add_argument("--targets", default=str(config.TARGET_DIR),
                    help="folder with the target files (default: the repo targets; tests only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-evals", type=int, default=config.MAX_EVALS,
                    help="successful evaluations in total, resumes included")
    ap.add_argument("--check-only", action="store_true", help="startup checks only")
    ap.add_argument("--smoke", action="store_true", help="2 targets, 2 evaluations")
    ap.add_argument("--steps", type=int, default=None, help="smoke test only")
    ap.add_argument("--sequential", action="store_true", help="no Slurm jobs (local test)")
    ap.add_argument("--device", default=None, help="local test only (default: gpu)")
    ap.add_argument("--partition", default=os.environ.get("R41_GPU_PARTITION"),
                    help="default: the campaign's partition")
    ap.add_argument("--account", default=os.environ.get("R41_ACCOUNT", "zeelab"))
    ap.add_argument("--mem", default="10G")
    ap.add_argument("--job-time", default=None, help="default: the campaign's")
    ap.add_argument("--max-wait-h", type=float, default=None, help="default: the campaign's")
    ap.add_argument("--max-job-retries", type=int, default=2,
                    help="resubmissions of a failed GPU job before the evaluation fails")
    ap.add_argument("--modules", default=os.environ.get("R41_MODULES", "cuda/11.8"))
    ap.add_argument("--venv", default=os.environ.get("R41_VENV", ""))
    ap.add_argument("--mc-dfm-root", default=os.environ.get(
        "MC_DFM_ROOT", "/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM"))
    a = ap.parse_args(argv)
    c = config.CAMPAIGNS[a.campaign]
    a.partition = a.partition or c["partition"]
    a.job_time = a.job_time or c["job_time"]
    a.max_wait_h = c["max_wait_h"] if a.max_wait_h is None else a.max_wait_h

    rows = config.targets(a.campaign)
    if a.smoke:
        rows = [t for t in rows if t["id"] in c["smoke_ids"]]
    datasets = build_datasets(rows, a.targets)
    startup_checks(a.campaign, rows, datasets, a.out)
    if a.check_only:
        return

    if a.mc_dfm_root:
        sys.path.insert(0, a.mc_dfm_root)
    import bo   # needs hoomd; the startup checks do not

    ps = bo.ParamSpace(c["param_cfg"])
    print(bo.describe_training_config(ps, mode="map"))
    sim_defaults = {"N": config.N, "plot": False}
    if a.device is not None:
        sim_defaults["device"] = a.device
    if a.steps is not None:
        if not a.smoke:
            ap.error("--steps is for --smoke only")
        sim_defaults["steps"] = int(a.steps)

    ffpath = str(REPO / config.FORMFACTOR)
    objective = bo.make_global_objective(
        datasets, ps, ffpath=ffpath, out_root=a.out, trim_tail=config.TRIM_TAIL,
        sim_defaults=sim_defaults, mode="map", scattering_method="saxsfft",
        scattering_kwargs={}, metric=config.METRIC, compare_q_range=config.COMPARE_Q_RANGE,
        metric_kwargs=dict(config.METRIC_KWARGS), parallel=not a.sequential,
        parallel_cfg=parallel_cfg(a),
    )
    max_evals = 2 if a.smoke else a.max_evals
    best, history = bo.run_bo_resumable(
        objective, ps, ffpath, a.out, max_evals=max_evals, seed=config.BO_SEED,
        gp_log_dir=os.path.join(a.out, "gp_log"),
    )
    print(f"[r41] {c['name']} best:", ps.decode(best), "loss:", min(history))


if __name__ == "__main__":
    main()
