"""Loss settings for measured targets (campaigns/r4-measured/measured_loss.py,
TIMELINE 2.1): the lower-bound rule, the classification of the 18 targets,
the flat-curve test, and the trimmed target files."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datasets import Dataset
from metrics import SHIFT_RMSE_DEFAULTS, detect_first_peak, shift_rmse_loss, shift_rmse_params

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "campaigns" / "r4-measured"))
import measured_loss as ml  # noqa: E402


def _targets():
    out = {}
    for name in ml.target_names():
        arr, q_lo = ml.measured_target(ml.SQ_DIR / f"{name}_sq.npy")
        out[name] = (arr, q_lo)
    return out


@pytest.fixture(scope="module")
def targets():
    return _targets()


def _is_0mM(name):
    return ml.parse_condition(name)["C_NaCl"] == 0


# ---------------------------------------------------------------- settings

def test_settings_are_valid_and_defaults_untouched():
    p = shift_rmse_params(ml.METRIC_KWARGS)
    assert p["peak_search_range"] == (0.006, 0.03)
    assert p["dispersed_delta"] == 0.2 and p["dispersed_shift"] == 0.5
    assert p["intensity_scale"] == "none"
    assert ml.COMPARE_Q_RANGE == (0.006, 0.10)
    # virtual-data campaigns keep the shift_rmse defaults
    assert SHIFT_RMSE_DEFAULTS["peak_search_range"] == (0.006, 0.12)
    assert SHIFT_RMSE_DEFAULTS["dispersed_delta"] == 0.5
    assert SHIFT_RMSE_DEFAULTS["dispersed_shift"] == 0.0
    assert SHIFT_RMSE_DEFAULTS["intensity_scale"] == "asymptote"


def test_target_set():
    names = ml.target_names()
    assert len(names) == 18
    assert not set(names) & set(ml.EXCLUDED)
    assert sum(_is_0mM(n) for n in names) == 3
    assert ml.parse_condition("chol_100_nacl_10_bridge_80") == {
        "L_bridge": 80.0, "C_anchor": 100.0, "C_NaCl": 10.0}


# ---------------------------------------------------------------- lower-bound rule

def test_q_lo_rule_synthetic():
    q = np.linspace(0.003, 0.05, 200)
    # rise above 1, then below 1 from q = 0.012 on
    s = np.where(q < 0.012, 2.0, 0.8)
    lo = ml.target_q_lo(np.column_stack([q, s]))
    assert 0.0115 < lo < 0.0125
    # already below 1 at the lowest q: the bound is the first point
    assert ml.target_q_lo(np.column_stack([q, np.full_like(q, 0.7)])) == pytest.approx(q[0])
    # never below 1: no bound, raise
    with pytest.raises(ValueError, match="never drops below 1"):
        ml.target_q_lo(np.column_stack([q, np.full_like(q, 1.3)]))
    # only q <= 0.03 counts
    s2 = np.where(q < 0.035, 1.2, 0.8)
    with pytest.raises(ValueError):
        ml.target_q_lo(np.column_stack([q, s2]))


def test_q_lo_on_measured(targets):
    for name, (arr, q_lo) in targets.items():
        if _is_0mM(name):
            assert 0.012 < q_lo < 0.013, name    # after the low-q rise
        else:
            assert q_lo < 0.0075, name           # before the first peak (q1 >= 0.0105)
        assert arr[0, 0] >= q_lo and arr.shape[1] == 3


def test_classification(targets):
    """15 aggregated targets have their first peak at q 0.0105-0.0141, the
    three 0 mM targets are dispersed."""
    kw = shift_rmse_params(ml.METRIC_KWARGS)
    for name, (arr, _) in targets.items():
        pk = detect_first_peak(arr[:, :2], search_range=kw["peak_search_range"],
                               dispersed_delta=kw["dispersed_delta"])
        if _is_0mM(name):
            assert pk.dispersed and pk.s_max - 1 < 0.05, name
        else:
            assert not pk.dispersed and pk.n_peaks_found >= 1, name
            assert 0.0104 < pk.q1 < 0.0142, name
            assert pk.s_max - 1 > 0.27, name


# ---------------------------------------------------------------- flat-curve test

def test_flat_loses_on_aggregated_and_wins_on_0mM(targets):
    """A flat S = 1 must score worse than the target with its log contrast
    doubled or tripled (structure at the right spacing, peaks too tall) on
    every aggregated target, and best on the dispersed 0 mM targets."""
    for name, (arr, _) in targets.items():
        q, s = arr[:, 0], np.clip(arr[:, 1], 1e-3, None)
        flat = shift_rmse_loss(arr[:, :2], np.column_stack([q, np.ones_like(q)]),
                               ml.COMPARE_Q_RANGE, metric_kwargs=ml.METRIC_KWARGS)[0]
        if _is_0mM(name):
            assert flat < 0.2, name
            continue
        for k in (2, 3):
            tall = shift_rmse_loss(arr[:, :2], np.column_stack([q, s ** k]),
                                   ml.COMPARE_Q_RANGE, metric_kwargs=ml.METRIC_KWARGS)[0]
            assert tall < flat, (name, k)


def test_comparison_starts_after_low_q_rise(targets):
    """The comparison window starts at the higher of 0.006 and the target's
    lower bound: 0.006 for the aggregated targets, the bound (after the
    low-q rise) for the 0 mM targets."""
    for name in ("chol_100_nacl_10_bridge_20", "chol_060_nacl_00_bridge_20"):
        arr, q_lo = targets[name]
        q = arr[:, 0]
        sim = np.column_stack([np.linspace(0.001, 0.2, 800), np.ones(800)])
        diag = shift_rmse_loss(arr[:, :2], sim, ml.COMPARE_Q_RANGE,
                               metric_kwargs=ml.METRIC_KWARGS)[1]
        assert diag["grid_lo"] * diag["x_scale_tgt"] == pytest.approx(max(q[0], 0.006)), name


def test_flat_ties_doubled_contrast_without_penalty(targets):
    """The R4 failure: with dispersed_shift 0, flat and doubled log contrast
    score the same (|log S| either way)."""
    kw = dict(ml.METRIC_KWARGS, dispersed_shift=0.0)
    arr, _ = targets["chol_100_nacl_10_bridge_20"]
    q, s = arr[:, 0], np.clip(arr[:, 1], 1e-3, None)
    flat = shift_rmse_loss(arr[:, :2], np.column_stack([q, np.ones_like(q)]),
                           ml.COMPARE_Q_RANGE, metric_kwargs=kw)[0]
    doubled = shift_rmse_loss(arr[:, :2], np.column_stack([q, s ** 2]),
                              ml.COMPARE_Q_RANGE, metric_kwargs=kw)[0]
    assert doubled == pytest.approx(flat, abs=0.005)


# ---------------------------------------------------------------- target files

def test_write_targets(tmp_path, targets):
    rows = ml.write_targets(tmp_path)
    assert [r["name"] for r in rows] == ml.target_names()
    meta = json.loads((tmp_path / "targets.json").read_text())
    assert meta["metric_kwargs"]["dispersed_shift"] == 0.5
    assert len(meta["targets"]) == 18
    for r in rows:
        arr, q_lo = targets[r["name"]]
        ds = Dataset(id=r["name"], exp_path=tmp_path / f"{r['name']}_sq.npy", datatype="sq")
        np.testing.assert_array_equal(ds.load_exp_curve(), arr[:, :2])
        assert r["q_lo"] == q_lo and r["n_points"] == arr.shape[0]
