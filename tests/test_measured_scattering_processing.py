"""Measured S(q) -> BO targets (measured_scattering_processing.py) and the
Huat settings (Sq_measured/targets_config.json), TIMELINE 2.1: the processing
steps, the classification of the 18 targets, the flat-curve test, and the
committed target files."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

import measured_scattering_processing as msp
from datasets import Dataset
from metrics import SHIFT_RMSE_DEFAULTS, detect_first_peak, shift_rmse_loss, shift_rmse_params

SQ_DIR = (Path(__file__).resolve().parents[1] / "Experimental_Data" / "Huat"
          / "SAXS_data_rt_Collection" / "Sq_measured")
CONFIG = SQ_DIR / "targets_config.json"
CFG = msp.load_config(CONFIG)
KW = CFG["metric_kwargs"]
Q_RANGE = tuple(CFG["compare_q_range"])
Q_HI = KW["peak_search_range"][1]


@pytest.fixture(scope="module")
def targets():
    """name -> (processed [q, S, sigma_S], q_lo, S <= 0 points dropped)."""
    return {t["name"]: msp.process_target(np.load(SQ_DIR / t["file"]), Q_HI)
            for t in CFG["targets"]}


# The test data without salt; used only to state what is expected of them.
NO_SALT = {t["name"] for t in CFG["targets"] if t["C_NaCl"] == 0}


def _loss(tgt, s, **kw):
    q = tgt[:, 0]
    return shift_rmse_loss(tgt[:, :2], np.column_stack([q, s]), Q_RANGE,
                           metric_kwargs=dict(KW, **kw))[0]


# ---------------------------------------------------------------- settings JSON

def test_settings_are_valid_and_defaults_untouched():
    p = shift_rmse_params(KW)
    assert p["peak_search_range"] == (0.006, 0.03)
    assert p["dispersed_delta"] == 0.2 and p["dispersed_shift"] == 0.5
    assert p["intensity_scale"] == "none"
    assert Q_RANGE == (0.006, 0.10)
    assert CFG["metric"] == "shift_rmse"
    assert CFG["datatype"] == "sq" and CFG["trim_tail"] == 0
    # virtual-data campaigns keep the shift_rmse defaults
    assert SHIFT_RMSE_DEFAULTS["peak_search_range"] == (0.006, 0.12)
    assert SHIFT_RMSE_DEFAULTS["dispersed_delta"] == 0.5
    assert SHIFT_RMSE_DEFAULTS["dispersed_shift"] == 0.0
    assert SHIFT_RMSE_DEFAULTS["intensity_scale"] == "asymptote"


def test_target_list_covers_the_bridged_curves():
    """Every S(q) file is either a target or excluded; the conditions written
    in the JSON are those of the file name."""
    names = [t["name"] for t in CFG["targets"]]
    assert len(names) == 18 and len(CFG["excluded"]) == 4 and len(NO_SALT) == 3
    on_disk = {p.name[:-len("_sq.npy")] for p in SQ_DIR.glob("*_sq.npy")}
    assert set(names) | set(CFG["excluded"]) == on_disk
    for t in CFG["targets"]:
        c_anchor, c_nacl, l_bridge = map(
            int, re.fullmatch(r"chol_(\d+)_nacl_(\d+)_bridge_(\d+)", t["name"]).groups())
        assert (t["C_anchor"], t["C_NaCl"], t["L_bridge"]) == (c_anchor, c_nacl, l_bridge)
        assert t["file"] == f"{t['name']}_sq.npy"


def test_load_config_rejects_repeated_names(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"targets": [{"name": "a"}, {"name": "a"}], "excluded": {}}))
    with pytest.raises(ValueError, match="listed twice"):
        msp.load_config(p)
    p.write_text(json.dumps({"targets": [{"name": "a"}], "excluded": {"a": "why"}}))
    with pytest.raises(ValueError, match="both in targets"):
        msp.load_config(p)


# ---------------------------------------------------------------- processing steps

def test_q_lo_rule_synthetic():
    q = np.linspace(0.003, 0.05, 200)
    # rise above 1, then below 1 from q = 0.012 on
    s = np.where(q < 0.012, 2.0, 0.8)
    assert 0.0115 < msp.target_q_lo(np.column_stack([q, s]), 0.03) < 0.0125
    # already below 1 at the lowest q: the bound is the first point
    assert msp.target_q_lo(np.column_stack([q, np.full_like(q, 0.7)]), 0.03) == pytest.approx(q[0])
    # never below 1: no bound, raise
    with pytest.raises(ValueError, match="never drops below 1"):
        msp.target_q_lo(np.column_stack([q, np.full_like(q, 1.3)]), 0.03)
    # only q <= q_hi counts
    s2 = np.column_stack([q, np.where(q < 0.035, 1.2, 0.8)])
    with pytest.raises(ValueError):
        msp.target_q_lo(s2, 0.03)
    assert 0.034 < msp.target_q_lo(s2, 0.045) < 0.036


def test_process_target_synthetic():
    """Cut at the bound, then S <= 0 dropped; columns kept, input unchanged."""
    q = np.linspace(0.003, 0.05, 200)
    s = np.where(q < 0.012, 2.0, 0.8)
    s[150], s[160] = -0.3, 0.0
    curve = np.column_stack([q, s, 0.1 * np.ones_like(q)])
    before = curve.copy()
    out, q_lo, n_dropped = msp.process_target(curve, 0.03)
    np.testing.assert_array_equal(curve, before)
    assert n_dropped == 2 and (out[:, 1] > 0).all() and out.shape[1] == 3
    np.testing.assert_array_equal(out, curve[(q >= q_lo) & (s > 0)])


def test_processed_targets(targets):
    for name, (arr, q_lo, _) in targets.items():
        if name in NO_SALT:
            assert 0.012 < q_lo < 0.013, name    # after the low-q rise
        else:
            assert q_lo < 0.0075, name           # before the first peak (q1 >= 0.0105)
        assert arr[0, 0] >= q_lo and arr.shape[1] == 3
        assert (arr[:, 1] > 0).all(), name


def test_classification(targets):
    """15 aggregated targets have their first peak at q 0.0105-0.0141, the
    three 0 mM targets are dispersed."""
    kw = shift_rmse_params(KW)
    for name, (arr, _, _) in targets.items():
        pk = detect_first_peak(arr[:, :2], search_range=kw["peak_search_range"],
                               dispersed_delta=kw["dispersed_delta"])
        if name in NO_SALT:
            assert pk.dispersed and pk.s_max - 1 < 0.05, name
        else:
            assert not pk.dispersed and pk.n_peaks_found >= 1, name
            assert 0.0104 < pk.q1 < 0.0142, name
            assert pk.s_max - 1 > 0.27, name


# ---------------------------------------------------------------- loss on the targets

def test_flat_curve_loses_on_aggregated_targets(targets):
    """A flat S = 1 must score worse than the target with its log contrast
    doubled or tripled (right spacing, peaks too tall) on every aggregated
    target. On the 0 mM targets nothing has a peak, so flat pays no penalty."""
    for name, (arr, _, _) in targets.items():
        s = arr[:, 1]
        flat = _loss(arr, np.ones_like(s))
        if name in NO_SALT:
            assert flat < 0.2, name
            continue
        for k in (2, 3):
            assert _loss(arr, s ** k) < flat, (name, k)


def test_flat_ties_doubled_contrast_without_penalty(targets):
    """The R4 failure: with dispersed_shift 0, flat and doubled log contrast
    score the same (|log S| either way)."""
    arr = targets["chol_100_nacl_10_bridge_20"][0]
    flat = _loss(arr, np.ones(len(arr)), dispersed_shift=0.0)
    doubled = _loss(arr, arr[:, 1] ** 2, dispersed_shift=0.0)
    assert doubled == pytest.approx(flat, abs=0.005)


def test_comparison_starts_at_the_higher_bound(targets):
    """The comparison starts at the higher of the lower end of compare_q_range
    and the first q of the target, for every target."""
    sim = np.column_stack([np.linspace(0.001, 0.2, 800), np.ones(800)])
    for name, (arr, _, _) in targets.items():
        diag = shift_rmse_loss(arr[:, :2], sim, Q_RANGE, metric_kwargs=KW)[1]
        start = diag["grid_lo"] * diag["x_scale_tgt"]
        assert start == pytest.approx(max(arr[0, 0], Q_RANGE[0])), name


# ---------------------------------------------------------------- target files

def test_write_targets_and_committed_files(tmp_path, targets):
    """A new run gives the committed files in Sq_measured/targets/, they load
    through Dataset, and the S(q) files are the recorded sources."""
    rows = msp.write_targets(CONFIG, tmp_path)
    committed = SQ_DIR / "targets"
    assert json.loads((tmp_path / "targets.json").read_text()) == \
        json.loads((committed / "targets.json").read_text())
    assert {p.name for p in committed.glob("*.npy")} == {t["file"] for t in CFG["targets"]}
    for r in rows:
        arr, q_lo, n_dropped = targets[r["name"]]
        np.testing.assert_array_equal(np.load(committed / r["file"]), arr)
        assert msp._md5(committed / r["file"]) == r["md5"]
        assert (r["q_lo"], r["n_points"], r["n_nonpositive_dropped"]) == (q_lo, len(arr), n_dropped)
        ds = Dataset(id=r["name"], exp_path=committed / r["file"], datatype=CFG["datatype"])
        np.testing.assert_array_equal(ds.load_exp_curve(trim_tail=CFG["trim_tail"]), arr[:, :2])


def test_write_targets_never_overwrites_the_measured_files():
    with pytest.raises(ValueError, match="folder of the measured"):
        msp.write_targets(CONFIG, SQ_DIR)
