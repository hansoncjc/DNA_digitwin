"""
R4.1c, before the BO (TIMELINE 2.11): the stiffest corner of its box at the
production settings.

    python stiff_check.py --list
    python stiff_check.py --out ROOT                # full length (22,500,000 steps)
    python stiff_check.py --out ROOT --judge-only   # checks again on a finished run

R4.1a/b ran n up to 20.7. The wider a_m box of R4.1c reaches n 25.8 and m 15.5
(20 bp, k at its lower bound, a_m and delta at their upper bounds), with U0 up
to 17.5 (C_anchor 140 at 40 mM, A and K_s at their upper bounds). The question
is whether the time step 0.001 still integrates it.

The simulation, the recorder of the closest pair and S(q) are those of
``campaigns/low-u0-check/run_low_u0.py``; the pair is sampled every 1000 steps
there (0.1 tau in the low-U0 check, 1 tau here: the core is 10^9 kT high, so
only a failed integration gets a pair into it).

Pass (``stiff_result.json``): every frame has N particles with finite
positions inside the box; every logged energy, temperature and pressure is
finite; the mean temperature of each quarter of the run is 1.00 +- 0.01; no
sample has a pair below 0.5 r0. A shortened run (--steps) is not judged.

The softest corner is not repeated: it is ``soft_U0.17`` of the low-U0 check
(TIMELINE 2.10, passed).
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "low-u0-check"))

import r41_config  # noqa: E402
import run_low_u0 as low  # noqa: E402
from datasets import physics_map  # noqa: E402

T_TOL = 0.01
BOX = r41_config.CAMPAIGNS["c"]["param_cfg"]
# Upper bound of every coefficient except k: n, m grow as k falls.
CORNER = {c: BOX[c]["bounds"][0 if c == "k" else 1] for c in BOX}


def stiffest_target():
    """The target of R4.1c with the largest U0 among those with the shortest bridge."""
    rows = r41_config.targets("c")
    shortest = min(t["L_bridge"] for t in rows)
    return max((t for t in rows if t["L_bridge"] == shortest),
               key=lambda t: physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **CORNER)["U0"])


def _point():
    t = stiffest_target()
    p = physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **CORNER)
    return {"id": "stiffest", "target": t["id"], "coefficients": CORNER, **p,
            "steps": low.config.STEPS, "pair_period": 1000, "run_kwargs": {},
            "criterion": False, "sq": True}


POINT = _point()


@contextlib.contextmanager
def _only_this_point():
    """run_low_u0 reads its points from its config module."""
    old = low.config.POINTS
    low.config.POINTS = [POINT]
    try:
        yield
    finally:
        low.config.POINTS = old


def judge(sim_dir):
    import gsd.hoomd
    sim_dir = Path(sim_dir)
    record = json.loads((sim_dir / "result.json").read_text())
    steps = record["run_kwargs"]["steps"]

    (path,) = sim_dir.glob("DNA_assembly_*.gsd")
    bad_frames, n_frames = [], 0
    with gsd.hoomd.open(str(path), "r") as traj:
        for i, frame in enumerate(traj):
            n_frames += 1
            x = np.asarray(frame.particles.position, dtype=float)
            half = np.asarray(frame.configuration.box[:3], dtype=float) / 2
            if (frame.particles.N != low.config.N or x.shape != (low.config.N, 3)
                    or not np.isfinite(x).all() or (np.abs(x) > half * (1 + 1e-5)).any()):
                bad_frames.append(i)

    log = pd.read_csv(sim_dir / "potential_energy.csv", sep="\t")
    log.columns = [c.lstrip("# ") for c in log.columns]
    T = pd.to_numeric(log["temperature"], errors="coerce").to_numpy(dtype=float)
    quarters = [float(np.mean(part)) for part in np.array_split(T, 4)]
    values = log.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    checks = {
        "all_frames_complete": not bad_frames and n_frames == -(-steps // low.FRAME_PERIOD),
        "log_finite": bool(np.isfinite(values).all()),
        "temperature": bool(all(abs(q - 1.0) <= T_TOL for q in quarters)),
        "no_pair_below_rmin": record["pairs"]["n_positive_samples"] == 0,
    }
    full = steps == POINT["steps"]
    out = {"point": record["point"], "steps": steps, "full_length": full,
           "n_frames": n_frames, "bad_frames": bad_frames[:20],
           "temperature_quarters": quarters, "pairs": record["pairs"],
           "first_peak": record.get("first_peak"),
           "simulation_seconds": record["recorder"]["simulation_seconds"],
           "sampling_seconds": record["recorder"]["seconds"],
           "checks": checks, "passed": all(checks.values()) if full else None}
    (sim_dir / "stiff_result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"STIFF CHECK: checks {checks}; T per quarter {[round(q, 4) for q in quarters]}; "
          f"passed {out['passed']}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="stiff_check")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="short test only; not judged")
    ap.add_argument("--device", default=None, help="local test only (default: gpu)")
    a = ap.parse_args(argv)
    with _only_this_point():
        if a.list:
            b = low.bounds(POINT)
            print(f"{POINT['target']} at {CORNER}: U0 {POINT['U0']:.3f}, r0 {POINT['r0']:.4f}, "
                  f"n {POINT['n']:.3f}, m {POINT['m']:.3f}; rmin {b['rmin']:.3f} "
                  f"(U {low.core_energy(POINT, b['rmin']):.2g} kT), rmax {b['rmax']:.3f}")
            return 0
        if not a.judge_only:
            low.run_one(0, a.out, a.steps, a.device)
    out = judge(Path(a.out) / POINT["id"])
    return 1 if out["passed"] is False else 0


if __name__ == "__main__":
    sys.exit(main())
