"""
R7.1j: one long simulation per point of ``long_config.POINTS``, then S(q) and
shift_rmse on each window of ``long_config.WINDOWS``.

    python run_long.py --list                      # points, table bounds, target md5; no simulation
    python run_long.py --index I --out ROOT        # one point (Slurm array task)
    python run_long.py --index I --out ROOT --score-only   # S(q) and loss again, trajectory kept

Every point is checked before anything is written (n > m, rmin < rmax < L/2,
target md5). A point whose folder already holds a trajectory is refused, so a
cut-off run cannot be mixed with a new one. Output of point I:

    ROOT/<id>/d0/DNA_assembly_*.gsd, potential_energy.csv, point_params.json
    ROOT/<id>/d0/<window>/S(q)_data/average_structure_factor.npy
    ROOT/<id>/d0/<window>/shift_rmse_diagnostics.json, compare_to_exp_saxsfft.png
"""
import argparse
import hashlib
import inspect
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import long_config as config  # noqa: E402


def bounds(point):
    """Table bounds; raises ValueError for n <= m or rmax >= L/2."""
    from simulation import resolve_table_bounds
    if not point["n"] > point["m"]:
        raise ValueError(f"n={point['n']} must exceed m={point['m']}")
    b = resolve_table_bounds(point["U0"], point["n"], point["m"], point["r0"],
                             N=config.N, density=config.DENSITY)
    if not b["rmin"] < b["rmax"] < b["L"] / 2:
        raise ValueError(f"table bounds rmin={b['rmin']:.4g} rmax={b['rmax']:.4g} L/2={b['L'] / 2:.4g}")
    return {k: b[k] for k in ("rmin", "rmax", "t_tol", "L")}


def check_target():
    md5 = hashlib.md5(config.TARGET.read_bytes()).hexdigest()
    if md5 != config.TARGET_MD5:
        raise ValueError(f"target md5 {md5} != {config.TARGET_MD5} ({config.TARGET})")
    return md5


def _output(*cmd):
    try:
        return subprocess.check_output(cmd, text=True).strip()
    except Exception:
        return None


def _git_head():
    """HEAD commit, with "-dirty" if tracked files differ from it."""
    head = _output("git", "-C", str(REPO), "rev-parse", "HEAD")
    dirty = _output("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no")
    return head + ("-dirty" if dirty else "") if head else None


def list_points():
    """Print every point with its table bounds; return the number that fail the checks."""
    failed = 0
    try:
        print(f"target {config.TARGET} md5 {check_target()}")
    except (OSError, ValueError) as e:
        failed += 1
        print(f"target FAILED: {e}")
    print(f"N {config.N}, density {config.DENSITY}, steps {config.STEPS}, frames {config.N_FRAMES}")
    for name, idx in config.WINDOWS.items():
        print(f"window {name}: {len(idx)} frames, {idx[0]}-{idx[-1]}")
    print(" #  id       U0       r0       n       m |   rmin   rmax  L/2 | source, metric_kwargs")
    for i, p in enumerate(config.POINTS):
        head = f"{i:2d} {p['id']:>3} {p['U0']:8.5f} {p['r0']:8.5f} {p['n']:7.4f} {p['m']:7.4f} |"
        try:
            b = bounds(p)
        except ValueError as e:
            failed += 1
            print(f"{head} FAILED: {e}")
            continue
        print(f"{head} {b['rmin']:6.4f} {b['rmax']:6.3f} {b['L'] / 2:4.0f} | {p['source']}, {p['metric_kwargs']}")
    print(f"{len(config.POINTS)} points, {failed} failed")
    return failed


def window_sq(gsd_path, frames, window_dir):
    """S(q) of ``frames``, forward-model settings otherwise. Goes through a
    symlink in ``window_dir`` so that saxs-fft's side files of the two windows
    do not overwrite each other (as structure_metrics.recompute_sq)."""
    from scattering import convert_to_SAXS_fft
    import numpy as np
    window_dir.mkdir(parents=True, exist_ok=True)
    link = window_dir / Path(gsd_path).name
    if not link.is_symlink():
        os.symlink(os.path.relpath(Path(gsd_path).resolve(), window_dir.resolve()), link)
    convert_to_SAXS_fft(str(window_dir), path=str(link), frames=frames, step=1)
    link.with_suffix(".txt").unlink(missing_ok=True)      # position text dump of all frames
    link.unlink()
    return np.load(window_dir / "S(q)_data" / "average_structure_factor.npy")


def score(point, sim_dir):
    """S(q) on every window first, then the losses: a failed metric on one
    window does not cost the S(q) of the other."""
    import gsd.hoomd
    import numpy as np
    import metrics
    gsds = sorted(sim_dir.glob("DNA_assembly_*.gsd"))
    if len(gsds) != 1:
        raise RuntimeError(f"expected one trajectory in {sim_dir}, found {len(gsds)}")
    with gsd.hoomd.open(str(gsds[0]), "r") as traj:
        n_frames = len(traj)
    if n_frames != config.N_FRAMES:
        raise RuntimeError(f"{gsds[0]} has {n_frames} frames, expected {config.N_FRAMES}")

    curves = {name: window_sq(gsds[0], idx, sim_dir / name) for name, idx in config.WINDOWS.items()}
    target_sq = np.load(config.TARGET)
    failed = []
    for name, sim_sq in curves.items():
        try:
            metrics._compare_shift_rmse(target_sq, sim_sq, str(sim_dir / name), None, point["metric_kwargs"])
        except metrics.MetricFailed as e:      # failed diagnostics are written
            failed.append(name)
            print(f"[r7.1j] {point['id']} {name}: metric FAILED: {e}")
            continue
        d = json.loads((sim_dir / name / "shift_rmse_diagnostics.json").read_text())
        print(f"[r7.1j] {point['id']} {name}: M4 {d['m4']:.6f}, q1 ratio {d['q1_ratio']}, loss {d['loss']:.6f}")
    if failed:
        raise RuntimeError(f"metric failed on {failed}")


def run_one(index, out_root, score_only=False):
    from simulation import run_simulation

    check_target()
    for p in config.POINTS:   # the whole set, so no array task runs if any point fails
        bounds(p)
    point = config.POINTS[index]
    sim_dir = Path(out_root) / point["id"] / "d0"
    if score_only:
        return score(point, sim_dir)
    if list(sim_dir.glob("*.gsd")):
        raise FileExistsError(f"{sim_dir} already holds a trajectory; use another --out, or --score-only")
    sim_dir.mkdir(parents=True, exist_ok=True)

    run_kwargs = {"N": config.N, "plot": False, "steps": config.STEPS}
    record = {
        "point": point,
        "table_bounds": bounds(point),
        "density": config.DENSITY,
        "run_kwargs": run_kwargs,
        "seed": inspect.signature(run_simulation).parameters["seed"].default,
        "windows": config.WINDOWS,
        "target": str(config.TARGET),
        "target_md5": config.TARGET_MD5,
        "git_head": _git_head(),
        "host": socket.gethostname(),
        "gpu": _output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    (sim_dir / "point_params.json").write_text(json.dumps(record, indent=2))

    result = run_simulation(
        density=config.DENSITY, U_0=point["U0"], r0=point["r0"], n=point["n"], m=point["m"],
        outdir=str(sim_dir), **run_kwargs,
    )
    record["sim_result"] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                            for k, v in dict(result).items()}
    (sim_dir / "point_params.json").write_text(json.dumps(record, indent=2))
    score(point, sim_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--index", type=int)
    ap.add_argument("--out", default="long")
    ap.add_argument("--score-only", action="store_true", help="S(q) and loss of an existing trajectory")
    a = ap.parse_args()
    if a.list:
        sys.exit(1 if list_points() else 0)
    if a.index is None:
        ap.error("--index or --list is required")
    run_one(a.index, a.out, a.score_only)


if __name__ == "__main__":
    main()
