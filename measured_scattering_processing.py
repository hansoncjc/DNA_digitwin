"""
Measured S(q) -> BO targets.

A measured data set has one JSON file next to its S(q) files (Huat:
``Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured/targets_config.json``).
It holds everything that belongs to that data set: the list of targets with
their conditions, the excluded curves with the reason, and the loss settings.
This module holds only the steps, the same for every curve:

1. ``process_target``: drop the rows with a non-finite q or S, sort by q, and
   drop the points with S <= 0. ``metrics`` clips them to 1e-12 before the
   log, so the loss would depend on how close a grid point falls to them.
   Every q is kept, the low-q rise included (TIMELINE 2.6): the comparison
   starts at the higher of the first q of the two curves, and the first peak
   is found with the ``peak_prominence`` rule of ``metrics``, which the rise
   does not affect.
2. ``write_targets``: write the processed curves and a record, ``targets.json``.

Until 2026-12-06 (TIMELINE 2.1) step 1 also cut each target at an automatic
lower bound (first q where the smoothed S drops below 1), so that the low-q
rise could not set the first peak.

The BO objective and the parallel worker read whole target files
(``exp_path``), so the steps are applied by writing new files; the measured
S(q) files are not changed. No step looks at the name or the conditions of a
curve.

    python measured_scattering_processing.py CONFIG_JSON [--out DIR]

Use in a campaign: ``load_config(path)`` gives the loss settings and the
conditions, the target files are in ``targets/`` next to the JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_config(path):
    """The settings JSON of a measured data set, checked for repeated names."""
    cfg = json.loads(Path(path).read_text())
    names = [t["name"] for t in cfg["targets"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a target is listed twice")
    both = sorted(set(names) & set(cfg["excluded"]))
    if both:
        raise ValueError(f"{path}: both in targets and in excluded: {both}")
    return cfg


def _finite_sorted(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr[:, :2]).all(axis=1)]
    return arr[np.argsort(arr[:, 0], kind="stable")]


def process_target(curve):
    """
    Processed target and the number of S <= 0 points dropped.

    ``curve`` is [q, S] or [q, S, sigma_S]; every column is kept.
    """
    arr = _finite_sorted(curve)
    positive = arr[:, 1] > 0
    return arr[positive], int((~positive).sum())


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write_targets(config_path, out_dir=None):
    """
    Process every target of the JSON and write it to ``out_dir`` (default:
    ``targets/`` next to the JSON) under its own file name, with
    ``targets.json``. The S(q) files are read from the folder of the JSON.
    Returns the rows of ``targets.json``.
    """
    config_path = Path(config_path)
    cfg = load_config(config_path)
    out_dir = config_path.parent / "targets" if out_dir is None else Path(out_dir)
    if out_dir.resolve() == config_path.parent.resolve():
        raise ValueError("out_dir is the folder of the measured S(q) files")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in cfg["targets"]:
        src = config_path.parent / t["file"]
        arr, n_dropped = process_target(np.load(src))
        dst = out_dir / t["file"]
        np.save(dst, arr)
        rows.append({**t, "q_first": float(arr[0, 0]), "n_points": int(arr.shape[0]),
                     "n_nonpositive_dropped": n_dropped,
                     "source_md5": _md5(src), "md5": _md5(dst)})
    record = {"made_by": Path(__file__).name,
              "config": config_path.name, "config_md5": _md5(config_path),
              "kept": "every q (no lower bound)",
              "dropped": "rows with non-finite q or S; points with S <= 0",
              "targets": rows}
    (out_dir / "targets.json").write_text(json.dumps(record, indent=2) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Measured S(q) -> BO targets")
    ap.add_argument("config", type=Path, help="settings JSON next to the S(q) files")
    ap.add_argument("--out", type=Path, default=None, help="default: targets/ next to the JSON")
    args = ap.parse_args()
    for r in write_targets(args.config, args.out):
        print(f"{r['name']}  first q {r['q_first']:.4f}  points {r['n_points']}  "
              f"S <= 0 dropped {r['n_nonpositive_dropped']}")


if __name__ == "__main__":
    main()
