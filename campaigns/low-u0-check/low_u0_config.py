"""
Check simulations below U0 = 0.5 (TIMELINE 2.10; author, 2026-12-19).

``datasets.U0_MIN`` = 0.5 is where task 0a (2026-10-08) checked that no pair
enters the zero-force core r < rmin = 0.5 r0. C_anchor 20 at 0 mM has
U0 = 0.2 A, so in the A box of R4.1a (from 0.85) U0 goes down to 0.17. These
runs check U0 = 0.17, 0.35 and 0.5 (control) at L_bridge = 20 bp, the only
bridge length that falls below 0.5 there, each with two potentials:

  best  coefficients of R4.1a eval 34 (full precision, bo_trajectory.csv);
  soft  the corner of the R4.1 box with the lowest U(0.5 r0) at 20 bp:
        k upper bound, a_m and delta lower bounds (31.7 kT at U0 = 0.17;
        tests/test_low_u0_check.py checks every corner).

Pass, for the six runs with ``criterion`` True: no sample with a pair below
0.5 r0 in the whole run, and no first peak in S(q) under the rule of the
measured targets (targets_config.json). The seventh run repeats the softest
potential at U0 = 0.17 with the tail cut at 0.01 kT instead of 0.1 kT; it
only shows whether the cutoff changes S(q).

Forward model otherwise as R4.1: function defaults (seed 42, 22,500,000
steps), N 5000, density 0.005. The closest pair distance is sampled every
PAIR_PERIOD steps over the whole run. On the 0a data, a spacing of 0.1 tau
keeps 98 % or more of the visits below rmin seen at 0.05 tau.

Index 7 is for the smoke test only: the 0a point U0 0.5, n 5.5, m 4, r0 2
(200 tau, sampled every 0.05 tau as in 0a), to compare with its old result.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "campaigns" / "r4.1-measured-all"))

from datasets import physics_map  # noqa: E402
from r41_config import CAMPAIGNS, DENSITY, METRIC_KWARGS, N  # noqa: E402,F401

L_BRIDGE, C_ANCHOR, C_NACL = 20.0, 20.0, 0.0
BOX = CAMPAIGNS["a"]["param_cfg"]        # k, a_m, delta are the same in R4.1a and R4.1b

# k, a_m, delta only: U0 is set below, and K_s has no effect at 0 mM.
SHAPES = {
    "best": {"k": 0.7900047718805663, "a_m": 4.0, "delta": 3.548076436130213},
    "soft": {"k": BOX["k"]["bounds"][1], "a_m": BOX["a_m"]["bounds"][0],
             "delta": BOX["delta"]["bounds"][0]},
}
U0_VALUES = (0.17, 0.35, 0.5)

STEPS = 22_500_000        # run_simulation default, as R4.1
PAIR_PERIOD = 100         # steps; 0.1 tau


def _point(shape, U0, **extra):
    A = U0 / (C_ANCHOR / 100.0)
    p = physics_map(L_BRIDGE, C_ANCHOR, C_NACL, A=A, K_s=0.0, **SHAPES[shape])
    tag = "_tail0.01" if "tail_energy_cut" in extra else ""
    return {"id": f"{shape}_U{U0:g}{tag}", "shape": shape, "A": A, "U0": U0,
            "r0": p["r0"], "n": p["n"], "m": p["m"], "steps": STEPS,
            "pair_period": PAIR_PERIOD, "run_kwargs": extra,
            "criterion": not extra, "sq": True}


POINTS = [_point(shape, U0) for U0 in U0_VALUES for shape in ("best", "soft")]
POINTS.append(_point("soft", 0.17, tail_energy_cut=0.01))

# 0a: 4_U0bound_stability_0a/k_0p5_0p55, pairs_U0.5_n5.5_m4_r2_k0.50_dt0.001_s42
# (job 41556534, A40, repo be510ba).
REFERENCE_0A = {"n_samples": 4001, "n_positive_samples": 0,
                "min_pair_distance_step0": 1.4515279071066964,
                "min_pair_distance_run": 1.1351}
POINTS.append({"id": "ref0a", "shape": "0a", "A": None, "U0": 0.5, "r0": 2.0, "n": 5.5, "m": 4.0,
               "steps": 200_000, "pair_period": 50, "run_kwargs": {}, "criterion": False, "sq": False})
