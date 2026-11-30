"""
R7.1i: one-step inverse design (physics-based endpoint) against the HS fluid
target rescaled in sigma_HS: hard-sphere fluid droplets at phi = 0.4 with
contact diameter sigma_HS = 2 sigma (s = 2), regenerated on klone with
inverse-targets/hs_fluid/ (lengths x s, times and dt x s^2; advisor meeting
2026-11-26, author 2026-11-29, TIMELINE 4.4). lambda_shift (lambda_old) =
2, paper lambda = 2/3 (TIMELINE 6.10).

The rescaled HS set (author, 2026-11-29): R7.1g (lambda_old 1), R7.1h (0)
and R7.1i (2), the counterparts of R7.1d, R7.1e and R7.1f on the rescaled
target. R7.1d-f stay as the record of the unreachable case (r0 about 1.16
needed, r0 >= 1.894 in the box). The two-step route is not rerun on this
target (author, 2026-11-29).

Rule: each of them is its R7.1d-f counterpart (r7.1f-onestep-hs-lam2/config.py)
with only the target and the GPU job settings (R6.5's, on ckpt-all) changed;
description and out_root follow the name.
Everything else as R7.1f: BO over x = (L_bridge, C_anchor, C_NaCl) through
the R3.2 eval-56 mapping file, R6 forward model, shift_rmse; box
mapping.physics_condition_box on the R6.6 ranges (r0 [1, 3.5], U0 [0.5, 8]),
salt 0-40 mM, L_bridge >= 5 bp: L_bridge 5-183.15 bp (r0 1.894-3.5),
C_anchor 41.57-170.52; initial point (80 bp, 100, 20 mM); batch BO 10 x 10
(max_evals 100), bo_seed 0, simulation seed 42; S(q) on CPU both sides.
GPU jobs with R6.5's settings (5 h, max_wait 8 h) on ckpt-all (author,
2026-11-30: the first submission on ckpt-g2, masters 43630145-47 of
2026-11-29, stayed pending overnight and was cancelled; gpu-l40 has only 4
GPUs; R7.1d-f ran on gpu-a40 4 h): the GPU job settings are the one thing
besides the target that differs from R7.1d-f. The target CPU S(q) was
computed on a gpu-l40 node (AMD EPYC 9534, g3090); ckpt-all nodes are of
several kinds and CPU S(q) depends on the CPU model
(inverse-targets/README.md), as for R6.5.

Reach: the target spacing needs r0 about 1.160 x 2 = 2.32 (R6.9: q1 ratio x
r0 = 1.160 near R6.6 eval 67; 1.12-1.19 at the 5 bp floor in R7.1d), i.e.
L_bridge about 52 bp, inside the box and inside the R3.2 training range
20-80 bp. Target q1 0.013641 A^-1 (R6.6: 0.027176), md5 ef0cc1e8ae199ea987ea75f112426f9f;
generated 2026-11-29 (job 43628945, inverse-targets/fluid_hs_rho0.095493_D46.42_pad2.154/meta.json).

Submission: README.md next to this file.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mapping import load_mapping, physics_condition_box  # noqa: E402

TARGETS = HERE.parent / "inverse-targets"
MAPPING = REPO / "campaigns" / "r3.2-physics-validate" / "mapping" / "r3.2_eval056.json"

R6_R0 = (1.0, 3.5)                      # r6.8c-hs-lam2/config.py search (= R6.6)
R6_U0 = (0.5, 8.0)
SALT = (0.0, 40.0)                      # mM, as R7.1
L_BRIDGE_MIN = 5.0                      # bp (author, 2026-11-23)
INIT = {"L_bridge": 80.0, "C_anchor": 100.0, "C_NaCl": 20.0}

BOX = physics_condition_box(load_mapping(MAPPING), R6_R0, R6_U0, SALT, L_BRIDGE_MIN)

CONFIG = {
    "description": "R7.1i one-step, lambda_shift = 2: BO over (L_bridge, C_anchor, C_NaCl) through the R3.2 "
                   "eval-56 mapping; HS fluid phi=0.4 rescaled to sigma_HS=2 (CPU S(q)); salt 0-40 mM, "
                   "box = image inside the R6.6 r0 and U0 ranges, L_bridge >= 5 bp "
                   "(r0 >= 1.894); batch BO 10 x 10 on ckpt-all",

    # md5 ef0cc1e8ae199ea987ea75f112426f9f (cpu/cpu_info.json, meta.json s_q.cpu), q1 0.013641
    "target": str(TARGETS / "fluid_hs_rho0.095493_D46.42_pad2.154" / "cpu" / "target_sq.npy"),
    "N": 5000,                         # meta.json, as R6.6
    "density": 0.005,

    "mapping": str(MAPPING),
    "search": {name: {"bounds": BOX[name], "init": INIT[name]} for name in
               ("L_bridge", "C_anchor", "C_NaCl")},

    "max_evals": 100,                  # first batch included, resumes counted
    "batch_size": 10,
    "bo_seed": 0,

    "out_root": "/gscratch/zeelab/hanson/codes/DNA_lipid_silica/testing/inverse/"
                "r7/r7.1i-onestep-hs-s2-lam2/Optimization_Results",
    "gp_log_dir": None,                # <out_root>/gp_log

    "potential": "mie_r0",
    "metric": "shift_rmse",
    "metric_kwargs": {"lambda_shift": 2.0},   # as R6.8c (r6.8c-hs-lam2/config.py)
    "scattering": "saxsfft",

    "mc_dfm_root": "/gscratch/zeelab/hanson/codes/DNA_lipid_silica/MC-DFM",

    # As R6.5 but on ckpt-all (one job per evaluation, 5 h limit; author 2026-11-30).
    "parallel": True,
    "parallel_cfg": {
        "partition": "ckpt-all",
        "account": "zeelab",
        "mem": "10G",
        "time": "05:00:00",
        "module_loads": ["cuda/11.8"],
        "venv_activate": "/gscratch/zeelab/hanson/codes/HOOMD-start/hoomd-venv/bin/activate",
        "max_job_retries": 2,
        "poll_interval": 30.0,
        "max_wait": 8 * 3600,          # from submission: 5 h job + 3 h in the queue
    },
}
