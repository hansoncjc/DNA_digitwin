"""
R4.1a / R4.1b / R4.1c: train the physics-based mapping on the measured targets
of TIMELINE 2.6 (TIMELINE 2.3; author, 2026-12-06) and 2.11 (R4.1c; author,
2026-12-19).

Targets, loss and comparison window are those of the measured data set,
read from ``Sq_measured/targets_config.json`` with
``measured_scattering_processing.load_config``: nothing about them is
restated here. The processed target files are in ``targets/`` next to the
JSON, with their md5 in ``targets/targets.json``. All campaigns keep low q
(``compare_q_range`` (0, 0.10) of the JSON).

Why a and b (limits of 2026-12-06): U0 = A (C_anchor / 100)(1 + K_s C_NaCl). In the R3.2 box
(A 0.85-2.5) C_anchor 20 at 0 mM maps below U0 = 0.5 over the whole box and
C_anchor 20 at 10 mM over 53 % of it, so every evaluation with those targets
fails ``check_mapped_params``. The author chose (2026-12-06):
  a (R4.1a): the 16 targets without C_anchor 20, A in [0.85, 5.0], init 2.0
             (R3.2's); the whole box maps every target inside the limits
             (smallest U0 0.51, C_anchor 60 at 0 mM).
  b (R4.1b): all 18 targets, A in [2.5, 5.0], init 3.0; A >= 2.5 is the
             smallest A for which C_anchor 20 at 0 mM reaches U0 = 0.5.
Everything else is R3.2's box and initial point (k, K_s, a_m, delta), one BO
point per evaluation, at most 100 successful evaluations, BO seed 0, forward
model as R3.2 (N 5000, density 0.005). Dataset ids are d<index in the JSON
target list>, so a target has the same id in every campaign.

R4.1c (TIMELINE 2.11). The limits are now U0 >= 0.17 and U(0.5 r0) >= 31 kT
(TIMELINE 2.10), so C_anchor 20 at 0 mM no longer forces A >= 2.5, and
C_anchor 140 at 0 mM is usable (TIMELINE 2.8):
  c (R4.1c): all 19 targets; A in [0.85, 2.5] (R4.1a found nothing better
             above 2.5), a_m in [2.91, 6.0] (R4.1a ended on its upper bound
             4.0); the initial point is R4.1a's. The whole box maps every
             target inside the limits. Its stiffest corner (n 25.8, U0 17.5)
             is beyond what R4.1a/b ran: ``stiff_check.py`` runs it first.
C_anchor 140 at 0 mM is last in the JSON (d18), so d0-d17 keep their ids. It
was not a target of a and b; both leave it out by name.
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "r3.2-physics-validate"))

from measured_scattering_processing import load_config  # noqa: E402
from train_config import DENSITY, N, PARAM_CFG as R32_PARAM_CFG  # noqa: E402,F401

TARGETS_CONFIG = REPO / "Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/targets_config.json"
TARGET_DIR = TARGETS_CONFIG.parent / "targets"
TARGETS_RECORD = TARGET_DIR / "targets.json"

DATA = load_config(TARGETS_CONFIG)
DATATYPE = DATA["datatype"]
TRIM_TAIL = DATA["trim_tail"]
METRIC = DATA["metric"]
METRIC_KWARGS = DATA["metric_kwargs"]
COMPARE_Q_RANGE = tuple(DATA["compare_q_range"])

# Not used for S(q) targets; make_global_objective and the worker take a path.
FORMFACTOR = "formfactors/sasmodels_sphere_fit.txt"

BO_SEED = 0       # torch seed of run_bo; simulations use the run_simulation default seed (42)
MAX_EVALS = 100   # successful evaluations in total, resumes included


def _md5_record():
    rec = json.loads(TARGETS_RECORD.read_text())
    return {row["file"]: row["md5"] for row in rec["targets"]}


def all_targets():
    """Every target of the JSON with its id (d<index>) and the md5 of targets.json."""
    md5 = _md5_record()
    return [dict(t, id=f"d{i}", md5=md5[t["file"]]) for i, t in enumerate(DATA["targets"])]


def _param_cfg(**changes):
    """R3.2's box and initial point with the given coefficients replaced."""
    cfg = copy.deepcopy(R32_PARAM_CFG)
    cfg.update(changes)
    return cfg


# Added to the JSON after R4.1a/b (TIMELINE 2.8, 2.11).
ADDED_FOR_C = "chol_140_nacl_00_bridge_20"


CAMPAIGNS = {
    "a": {
        "name": "R4.1a",
        "select": lambda t: t["C_anchor"] != 20.0 and t["name"] != ADDED_FOR_C,
        "selection": "the 18 targets of 2.6 without C_anchor 20 (16)",
        "param_cfg": _param_cfg(A={"bounds": (0.85, 5.00), "init": 2.0}),
        "partition": "gpu-a40",
        "job_time": "03:00:00",
        "max_wait_h": 6.0,
        "smoke_ids": ("d2", "d10"),   # C_anchor 60 at 0 mM; L_bridge 80
    },
    "b": {
        "name": "R4.1b",
        "select": lambda t: t["name"] != ADDED_FOR_C,
        "selection": "all 18 targets of 2.6",
        "param_cfg": _param_cfg(A={"bounds": (2.50, 5.00), "init": 3.0}),
        "partition": "ckpt-g2",
        "job_time": "03:00:00",
        "max_wait_h": 8.0,
        "smoke_ids": ("d0", "d10"),   # C_anchor 20 at 0 mM (U0 down to 0.5); L_bridge 80
    },
    "c": {
        "name": "R4.1c",
        "select": lambda t: True,
        "selection": "all 19 targets",
        "param_cfg": _param_cfg(A={"bounds": (0.85, 2.50), "init": 2.0},
                                a_m={"bounds": (2.91, 6.00), "init": 3.2727}),
        "partition": "gpu-a40",
        "job_time": "03:00:00",
        "max_wait_h": 6.0,
        "smoke_ids": ("d0", "d18"),   # C_anchor 20 at 0 mM; the target added for c
    },
}


def targets(campaign):
    """The targets of one campaign, in the order of the JSON."""
    sel = CAMPAIGNS[campaign]["select"]
    return [t for t in all_targets() if sel(t)]
