"""
TIMELINE 2.10: one simulation per point of ``low_u0_config.POINTS`` with the
unchanged ``simulation.run_simulation``, and a dense record of the closest
pair distance.

    python run_low_u0.py --list                          # points, table bounds; no simulation
    python run_low_u0.py --index I --out ROOT            # one point (Slurm array task)
    python run_low_u0.py --index I --out ROOT --score-only   # result.json and S(q) again
    python run_low_u0.py --index I --out ROOT --steps S  # smoke test only

Output of point I: ``ROOT/<id>/`` with the trajectory, ``close_pairs.csv``,
``S(q)_data/`` and ``result.json``. A folder that already holds a trajectory
is refused.

The recorder: ``run_simulation`` calls ``simulation._attach_thermo_log`` once,
at production step 0, with the HOOMD system. ``pair_recorder`` replaces that
function while the simulation runs: it calls the original, then attaches a
HOOMD callback that reads the positions and calls
``simulation.count_close_pairs``. It exerts no force. Columns as in task 0a
(run_close_pairs.py) without max_force and temperature. HOOMD calls the
callback before a step, so the last sample is at step STEPS - period.
"""
import argparse
import contextlib
import csv
import inspect
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import low_u0_config as config  # noqa: E402

COLUMNS = ("timestep", "prod_step", "tau", "n_pairs_below_rmin", "min_pair_distance")
FRAME_PERIOD = 50_000     # run_simulation's GSD period


def bounds(point):
    """Table bounds; raises ValueError outside the 0a limits of n and m (U0 is what is tested)."""
    from datasets import M_MIN, N_MIN, NM_GAP_MIN
    from simulation import resolve_table_bounds
    n, m = point["n"], point["m"]
    if n < N_MIN or m < M_MIN or n - m < NM_GAP_MIN:
        raise ValueError(f"n={n:.4g}, m={m:.4g} outside n >= {N_MIN}, m >= {M_MIN}, n-m >= {NM_GAP_MIN}")
    b = resolve_table_bounds(point["U0"], n, m, point["r0"], N=config.N, density=config.DENSITY,
                             **point["run_kwargs"])
    if not point["r0"] < b["rmax"]:
        raise ValueError(f"rmax={b['rmax']:.4g} does not exceed r0={point['r0']:.4g}")
    return {k: b[k] for k in ("rmin", "rmax", "t_tol", "tail_energy_cut", "L")}


def core_energy(point, rmin):
    """U(rmin) in kT: the barrier a pair has to climb to reach the zero-force core."""
    from simulation import mie_r0
    return float(mie_r0(rmin, None, None, point["U0"], point["n"], point["m"], point["r0"])[0])


@contextlib.contextmanager
def pair_recorder(csv_path, period, rmin, L, dt):
    """Sample the closest pair every ``period`` steps of the next run_simulation call."""
    import simulation
    original = simulation._attach_thermo_log
    stats = {"attached": 0, "n_samples": 0, "seconds": 0.0}

    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)

        def attach(filename, *args, system, **kwargs):
            logger = original(filename, *args, system=system, **kwargs)
            stats["attached"] += 1
            first = []

            def record(timestep):
                t0 = time.perf_counter()
                step = int(timestep)
                if not first:
                    first.append(step)
                prod = step - first[0]
                # Particle proxy: under numpy 2 the HOOMD 2.9.7 snapshot buffer is wrong.
                pos = np.array([p.position for p in system.particles], dtype=np.float64)
                n_close, d_min = simulation.count_close_pairs(pos, L, rmin)
                writer.writerow((step, prod, round(prod * dt, 6), n_close, repr(float(d_min))))
                stats["n_samples"] += 1
                if stats["n_samples"] % 1000 == 1:
                    handle.flush()
                stats["seconds"] += time.perf_counter() - t0

            simulation.hoomd.analyze.callback(callback=record, period=int(period), phase=-1)
            return logger

        simulation._attach_thermo_log = attach
        try:
            yield stats
        finally:
            simulation._attach_thermo_log = original


def pair_summary(csv_path, r0):
    """Entries below rmin and the closest approach over the whole run."""
    d = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding=None)
    d = np.atleast_1d(d)
    inside = np.asarray(d["n_pairs_below_rmin"]) > 0
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
    visits = edges[1::2] - edges[::2]
    i = int(np.argmin(d["min_pair_distance"]))
    return {
        "n_samples": int(d.size),
        "n_positive_samples": int(inside.sum()),
        "n_visits": int(visits.size),
        "longest_visit_samples": int(visits.max()) if visits.size else 0,
        "min_pair_distance_step0": float(d["min_pair_distance"][0]),
        "min_pair_distance_run": float(d["min_pair_distance"][i]),
        "min_pair_distance_over_r0": float(d["min_pair_distance"][i] / r0),
        "tau_of_min": float(d["tau"][i]),
        "last_tau": float(d["tau"][-1]),
    }


def first_peak(sq):
    """First-peak rule of the measured targets, as metrics.shift_rmse_loss applies it."""
    from metrics import _sanitize_curve, detect_first_peak, shift_rmse_params
    p = shift_rmse_params(config.METRIC_KWARGS)
    curve = _sanitize_curve(np.asarray(sq, dtype=float))
    pk = detect_first_peak(curve, search_range=p["peak_search_range"],
                           prominence_frac=p["prominence_frac"],
                           dispersed_delta=p["dispersed_delta"],
                           peak_prominence=p["peak_prominence"])
    num = lambda v: float(v) if np.isfinite(v) else None  # noqa: E731
    return {"dispersed": bool(pk.dispersed), "q1": num(pk.q1), "s_peak": num(pk.s_peak),
            "s_max": num(pk.s_max), "s_min": num(pk.baseline),
            "q_lowest": float(curve[0, 0]), "s_lowest_q": float(curve[0, 1]),
            "peak_search_range": list(p["peak_search_range"]),
            "peak_prominence": p["peak_prominence"]}


def _output(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _git_head():
    """HEAD commit, with "-dirty" if tracked files differ from it."""
    head = _output("git", "-C", str(REPO), "rev-parse", "HEAD")
    dirty = _output("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no")
    return head + ("-dirty" if dirty else "") if head else None


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def list_points():
    """Print every point with its table bounds; return the number that fail the checks."""
    failed = 0
    print(f"N {config.N}, density {config.DENSITY}; L_bridge {config.L_BRIDGE:g}, "
          f"C_anchor {config.C_ANCHOR:g}, C_NaCl {config.C_NACL:g}")
    print(" #  id                   U0      r0       n       m |  rmin U(rmin)/kT  rmax rmax/r0 tail/kT |"
          "    steps period samples criterion")
    for i, p in enumerate(config.POINTS):
        head = f"{i:2d} {p['id']:<17} {p['U0']:5.2f} {p['r0']:7.4f} {p['n']:7.4f} {p['m']:7.4f} |"
        try:
            b = bounds(p)
        except ValueError as e:
            failed += 1
            print(f"{head} FAILED: {e}")
            continue
        print(f"{head} {b['rmin']:5.3f} {core_energy(p, b['rmin']):10.1f} {b['rmax']:5.3f} "
              f"{b['rmax'] / p['r0']:7.3f} {b['tail_energy_cut']:7g} | {p['steps']:8d} {p['pair_period']:6d} "
              f"{-(-p['steps'] // p['pair_period']):7d} {p['criterion']}")
    print(f"{len(config.POINTS)} points, {failed} failed")
    return failed


def score(point, sim_dir):
    """Pair summary, then S(q) and the first peak; result.json is updated after each."""
    path = sim_dir / "result.json"
    record = json.loads(path.read_text())
    if "sim_result" not in record:
        raise RuntimeError(f"{path}: the simulation did not finish")
    steps = record["run_kwargs"]["steps"]

    pairs = pair_summary(sim_dir / "close_pairs.csv", point["r0"])
    expected = -(-steps // point["pair_period"])
    if pairs["n_samples"] != expected:
        raise RuntimeError(f"{pairs['n_samples']} pair samples, expected {expected}")
    record["pairs"] = pairs
    record["no_pair_below_rmin"] = pairs["n_positive_samples"] == 0
    if point["id"] == "ref0a":
        record["reference_0a"] = config.REFERENCE_0A
    _write(path, record)
    print(f"RESULT {point['id']}: positive {pairs['n_positive_samples']}/{pairs['n_samples']}, "
          f"min r {pairs['min_pair_distance_run']:.4f} = {pairs['min_pair_distance_over_r0']:.4f} r0, "
          f"step-0 min r {pairs['min_pair_distance_step0']:.4f}", flush=True)
    if point["id"] == "ref0a":
        print(f"0a reference: {config.REFERENCE_0A}")
    if not point["sq"]:
        return record

    from scattering import convert_to_SAXS_fft
    import gsd.hoomd
    gsds = sorted(sim_dir.glob("DNA_assembly_*.gsd"))
    if len(gsds) != 1:
        raise RuntimeError(f"expected one trajectory in {sim_dir}, found {len(gsds)}")
    with gsd.hoomd.open(str(gsds[0]), "r") as traj:
        n_frames = len(traj)
    if n_frames != -(-steps // FRAME_PERIOD):
        raise RuntimeError(f"{gsds[0]} has {n_frames} frames, expected {-(-steps // FRAME_PERIOD)}")
    convert_to_SAXS_fft(str(sim_dir), path=str(gsds[0]))
    sq = np.load(sim_dir / "S(q)_data" / "average_structure_factor.npy")
    record["n_frames"] = n_frames
    record["first_peak"] = first_peak(sq)
    record["no_first_peak"] = record["first_peak"]["dispersed"]
    record["full_length"] = steps == point["steps"]
    record["passed"] = (bool(record["no_pair_below_rmin"] and record["no_first_peak"])
                        if point["criterion"] and record["full_length"] else None)
    _write(path, record)
    print(f"RESULT {point['id']}: first peak {record['first_peak']}; passed {record['passed']}", flush=True)
    return record


def run_one(index, out_root, steps=None, device=None, score_only=False):
    for p in config.POINTS:      # the whole set, so no array task runs if any point fails
        bounds(p)
    point = config.POINTS[index]
    sim_dir = Path(out_root) / point["id"]
    if score_only:
        return score(point, sim_dir)

    from simulation import run_simulation
    if sim_dir.exists() and (list(sim_dir.glob("*.gsd")) or (sim_dir / "result.json").exists()):
        raise FileExistsError(f"{sim_dir} already holds a run; use another --out, or --score-only")
    sim_dir.mkdir(parents=True, exist_ok=True)

    b = bounds(point)
    run_kwargs = {"N": config.N, "plot": False, "steps": int(steps or point["steps"]), **point["run_kwargs"]}
    if device is not None:
        run_kwargs["device"] = device
    defaults = inspect.signature(run_simulation).parameters
    record = {
        "point": point, "table_bounds": b, "U_rmin_kT": core_energy(point, b["rmin"]),
        "density": config.DENSITY, "run_kwargs": run_kwargs,
        "seed": defaults["seed"].default, "dt": defaults["dt"].default,
        "git_head": _git_head(), "host": socket.gethostname(),
        "gpu": _output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    _write(sim_dir / "result.json", record)

    t0 = time.perf_counter()
    with pair_recorder(sim_dir / "close_pairs.csv", point["pair_period"], b["rmin"], b["L"],
                       record["dt"]) as stats:
        result = run_simulation(density=config.DENSITY, U_0=point["U0"], r0=point["r0"],
                                n=point["n"], m=point["m"], outdir=str(sim_dir), **run_kwargs)
        if stats["attached"] != 1:
            raise RuntimeError(f"pair recorder attached {stats['attached']} times, expected 1")
    seconds = time.perf_counter() - t0
    record["recorder"] = {**stats, "simulation_seconds": seconds,
                          "ms_per_sample": 1e3 * stats["seconds"] / max(stats["n_samples"], 1)}
    record["sim_result"] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                            for k, v in dict(result).items()}
    _write(sim_dir / "result.json", record)
    rest = (seconds - stats["seconds"]) / run_kwargs["steps"]
    full = rest * point["steps"] + stats["seconds"] / max(stats["n_samples"], 1) * (
        point["steps"] / point["pair_period"])
    print(f"TIMING {point['id']}: {seconds:.0f} s in total, {stats['seconds']:.0f} s of it sampling "
          f"({record['recorder']['ms_per_sample']:.1f} ms per sample); "
          f"scaled to {point['steps']} steps: {full / 3600:.2f} h", flush=True)
    return score(point, sim_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--index", type=int)
    ap.add_argument("--out", default="low_u0")
    ap.add_argument("--score-only", action="store_true", help="result.json and S(q) of a finished run")
    ap.add_argument("--steps", type=int, default=None, help="smoke test only")
    ap.add_argument("--device", default=None, help="local test only (default: run_simulation's gpu)")
    a = ap.parse_args()
    if a.list:
        sys.exit(1 if list_points() else 0)
    if a.index is None:
        ap.error("--index or --list is required")
    run_one(a.index, a.out, a.steps, a.device, a.score_only)


if __name__ == "__main__":
    main()
