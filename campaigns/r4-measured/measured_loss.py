"""
Loss settings and targets for training on measured S(q) (TIMELINE 2.1,
decided with the author on 2026-12-01). Used by the R4 rerun on all measured
curves (TIMELINE 2.3) and the machine-learned endpoint on them (3.3).

Targets: the measured S(q) of task 2.2,
``Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/<name>_sq.npy``
(columns q, S, sigma_S). 18 of the 22 bridged curves; excluded:
``chol_140_nacl_00_bridge_20`` (flagged in 2.2) and C_anchor 20 at 20, 30 and
40 mM (author, 2026-12-01: a low-q rise and a weak feature near q 0.026, not
the first peak near 0.013 of the other aggregated curves).

Lower bound of each target (one rule for every curve, no per-curve number):
smooth S with the Savitzky-Golay filter of the first-peak detector (5 points,
order 2) over q <= ``PEAK_Q_HI`` and keep the target from the first q where
the smoothed S is below 1. Measured S rises above 1 at the lowest q (up to
1.7-2.0 below q 0.012 in the 17 no-bridge references, so not structure); the
first peak of an aggregated curve comes after its correlation hole, where S
is below 1. On the 18 targets this keeps every first peak (q1 0.0105-0.0141)
and starts the three 0 mM curves at q 0.012-0.013, after their rise, where
they read as dispersed. A target that never drops below 1 raises.

Loss: ``shift_rmse`` with
- ``peak_search_range`` (0.006, 0.03): the first peak of every measured
  target lies below 0.0141; 0.03 stays below the first minimum of the form
  factor (0.0363), where dividing by a small P(q) amplifies the noise;
- ``dispersed_delta`` 0.2: weakest aggregated target 0.28, the 0 mM targets
  at most 0.00, flat simulated curves of the inverse runs at most 0.089;
- ``dispersed_shift`` 0.5: a simulation with no peak against a target with a
  peak (or the reverse) pays 0.5 instead of the spacing term. With 0 a flat
  S = 1 ties a curve with the target's log contrast doubled and beats
  anything taller, which made R4 prefer dispersed simulations;
- ``intensity_scale`` "none": measured S is 1.11-1.13 in the asymptote band;
- comparison window ``COMPARE_Q_RANGE`` (0.006, 0.10): it starts at the
  higher of 0.006 and the target's lower bound (the target file starts at
  that bound), so the low-q rise is never compared; S falls below 1 above
  q about 0.10 (background, task 2.2).
Virtual-data campaigns keep the ``shift_rmse`` defaults.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

REPO = Path(__file__).resolve().parents[2]
SQ_DIR = REPO / "Experimental_Data" / "Huat" / "SAXS_data_rt_Collection" / "Sq_measured"

PEAK_Q_HI = 0.03
METRIC = "shift_rmse"
METRIC_KWARGS = {
    "intensity_scale": "none",
    "peak_search_range": (0.006, PEAK_Q_HI),
    "dispersed_delta": 0.2,
    "dispersed_shift": 0.5,
}
COMPARE_Q_RANGE = (0.006, 0.10)
DATATYPE = "sq"
TRIM_TAIL = 0

EXCLUDED = {
    "chol_140_nacl_00_bridge_20": "flagged in task 2.2 (1800 mm only, sigma/I about 37 % at q 0.05)",
    "chol_020_nacl_20_bridge_20": "author 2026-12-01: low-q rise, feature near q 0.026",
    "chol_020_nacl_30_bridge_20": "author 2026-12-01: low-q rise, feature near q 0.026",
    "chol_020_nacl_40_bridge_20": "author 2026-12-01: low-q rise, feature near q 0.026",
}

_NAME = re.compile(r"chol_(\d{3})_nacl_(\d{2})_bridge_(\d{2})$")


def parse_condition(name):
    """``chol_100_nacl_10_bridge_20`` -> (L_bridge 20, C_anchor 100, C_NaCl 10)."""
    m = _NAME.match(name)
    if m is None:
        raise ValueError(f"not a bridged Huat curve name: {name!r}")
    c_anchor, c_nacl, l_bridge = (float(x) for x in m.groups())
    return {"L_bridge": l_bridge, "C_anchor": c_anchor, "C_NaCl": c_nacl}


def target_names(sq_dir=SQ_DIR):
    """Bridged curves in ``sq_dir`` minus ``EXCLUDED``, sorted."""
    names = sorted(p.name[:-len("_sq.npy")] for p in Path(sq_dir).glob("chol_*_sq.npy"))
    return [n for n in names if n not in EXCLUDED and parse_condition(n)["L_bridge"] > 0]


def _finite_sorted(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr[:, :2]).all(axis=1)]
    return arr[np.argsort(arr[:, 0], kind="stable")]


def target_q_lo(curve, q_hi=PEAK_Q_HI):
    """First q where the smoothed S (Savitzky-Golay 5, 2; q <= q_hi) is below 1."""
    arr = _finite_sorted(curve)
    q, s = arr[:, 0], arr[:, 1]
    m = q <= q_hi
    if int(m.sum()) < 5:
        raise ValueError(f"fewer than 5 points at q <= {q_hi}")
    below = np.flatnonzero(savgol_filter(s[m], window_length=5, polyorder=2) < 1.0)
    if below.size == 0:
        raise ValueError(f"smoothed S never drops below 1 at q <= {q_hi}: no lower bound")
    return float(q[m][below[0]])


def measured_target(path):
    """Target array [q, S, sigma_S] from ``q >= target_q_lo``, and that bound."""
    arr = _finite_sorted(np.load(path))
    q_lo = target_q_lo(arr)
    return arr[arr[:, 0] >= q_lo], q_lo


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write_targets(out_dir, sq_dir=SQ_DIR):
    """Write the trimmed targets and ``targets.json`` into ``out_dir``.

    The BO objective and the parallel worker read whole target files
    (``exp_path``), so the lower bound is applied by writing the trimmed
    curves; ``Sq_measured/`` is not changed. Returns the manifest rows.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in target_names(sq_dir):
        src = Path(sq_dir) / f"{name}_sq.npy"
        arr, q_lo = measured_target(src)
        dst = out_dir / f"{name}_sq.npy"
        np.save(dst, arr)
        rows.append({"name": name, **parse_condition(name), "q_lo": q_lo,
                     "n_points": int(arr.shape[0]), "source_md5": _md5(src),
                     "md5": _md5(dst)})
    meta = {"rule": "q from the first point where the Savitzky-Golay (5, 2) smoothed S "
                    f"at q <= {PEAK_Q_HI} is below 1",
            "metric": METRIC,
            "metric_kwargs": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in METRIC_KWARGS.items()},
            "compare_q_range": list(COMPARE_Q_RANGE),
            "excluded": EXCLUDED,
            "targets": rows}
    (out_dir / "targets.json").write_text(json.dumps(meta, indent=2))
    return rows
