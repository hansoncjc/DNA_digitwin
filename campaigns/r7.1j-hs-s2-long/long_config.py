"""
R7.1j: the best evaluations of R7.1g, R7.1h and R7.1i at twice the length
(TIMELINE 4.5; author, 2026-12-01). Fixed points, no BO, no mapping.

Question: at the target spacing, R7.1g eval 54 and R7.1i eval 67 end with 4
and 5 droplets that are still merging (target: one), and 96-97 % of their
squared residual is at x = q/q1 < 0.7. Do the droplets merge in a longer run,
and does the low-q residual drop? R7.1h eval 86 (r0 = 3.5 wall) has had 2
droplets since about frame 150.

Each point runs from scratch for STEPS = 45,000,000 steps (900 GSD frames;
R7.1g-i: 22,500,000 steps, 450 frames). Everything else is the forward model
of R7.1g-i: function defaults of run_simulation (seed 42) and
convert_to_SAXS_fft, N 5000, density 0.005.

S(q) is computed on two windows of the same trajectory, on the same node:
the frames the original runs used (350-445, every 5th) and the last 100
frames (800-895, every 5th). The effect of the length is the difference
between these two. New run against old run is not: GPU reruns are not
guaranteed bitwise repeatable (R6.9 control: M4 0.233 against 0.190).
"""
from pathlib import Path

TARGETS = Path(__file__).resolve().parents[1] / "inverse" / "inverse-targets"

# Same file as r7.1g-i config.py (cpu/cpu_info.json, meta.json s_q.cpu).
TARGET = TARGETS / "fluid_hs_rho0.095493_D46.42_pad2.154" / "cpu" / "target_sq.npy"
TARGET_MD5 = "ef0cc1e8ae199ea987ea75f112426f9f"
N = 5000
DENSITY = 0.005

STEPS = 45_000_000
N_FRAMES = 900          # one frame every 50,000 production steps, step 0 included

# Lists, because saxs-fft applies `step` only to 'last:N'.
WINDOWS = {
    "f350_445": list(range(350, 450, 5)),   # 'last:100', step 5 of the original 450 frames
    "f800_895": list(range(800, 900, 5)),   # 'last:100', step 5 of the 900 frames
}

# Full precision from <run>/Optimization_Results/eval_<id>/d0/sim_params_d0.csv
# (Desktop packs ~/Desktop/r7/ghi/, 2026-12-01). metric_kwargs as the original
# run; M4 and the q1 ratio do not depend on lambda_shift. "conditions" is
# provenance only; tests/test_r71j_long.py checks it against the mapping.
POINTS = [
    {"id": "g54", "source": "R7.1g eval 54", "metric_kwargs": {},
     "U0": 1.844144127186716, "r0": 2.282062209192871,
     "n": 11.744641998715082, "m": 5.711564991427359,
     "conditions": {"L_bridge": 48.01590124466072, "C_anchor": 78.9119954435096,
                    "C_NaCl": 13.002867029127803}},
    {"id": "h86", "source": "R7.1h eval 86", "metric_kwargs": {"lambda_shift": 0.0},
     "U0": 1.405643636111624, "r0": 3.5,
     "n": 9.237393375585766, "m": 4.492258905959912,
     "conditions": {"L_bridge": 183.15217261819637, "C_anchor": 84.08884781886519,
                    "C_NaCl": 5.3745227608199855}},
    {"id": "i67", "source": "R7.1i eval 67", "metric_kwargs": {"lambda_shift": 2.0},
     "U0": 1.8712685817031702, "r0": 2.252669804219493,
     "n": 11.865398582398557, "m": 5.770290414980189,
     "conditions": {"L_bridge": 44.75466734192498, "C_anchor": 41.56793652873991,
                    "C_NaCl": 37.82221211431983}},
]
