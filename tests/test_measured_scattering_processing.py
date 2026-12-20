"""Measured S(q) -> BO targets (measured_scattering_processing.py) and the
Huat settings (Sq_measured/targets_config.json), TIMELINE 2.1, revised in 2.6
(DOPC P(q), every q kept, first peak by peak_prominence) and 2.11 (C_anchor 140
at 0 mM added): the processing
steps, the classification of the 19 targets, the flat-curve test, and the
committed target files."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import find_peaks, savgol_filter

import measured_scattering_processing as msp
from datasets import Dataset
from metrics import SHIFT_RMSE_DEFAULTS, detect_first_peak, shift_rmse_loss, shift_rmse_params

SQ_DIR = (Path(__file__).resolve().parents[1] / "Experimental_Data" / "Huat"
          / "SAXS_data_rt_Collection" / "Sq_measured")
CONFIG = SQ_DIR / "targets_config.json"
CFG = msp.load_config(CONFIG)
KW = CFG["metric_kwargs"]
Q_RANGE = tuple(CFG["compare_q_range"])
PARAMS = shift_rmse_params(KW)


@pytest.fixture(scope="module")
def targets():
    """name -> (processed [q, S, sigma_S], S <= 0 points dropped)."""
    return {t["name"]: msp.process_target(np.load(SQ_DIR / t["file"]))
            for t in CFG["targets"]}


def _first_peak(arr):
    return detect_first_peak(arr[:, :2], search_range=PARAMS["peak_search_range"],
                             prominence_frac=PARAMS["prominence_frac"],
                             dispersed_delta=PARAMS["dispersed_delta"],
                             peak_prominence=PARAMS["peak_prominence"])


def _prominences(arr):
    """(q, prominence) of every local maximum of the smoothed curve in the
    search window, as the first-peak rule sees them."""
    lo, hi = PARAMS["peak_search_range"]
    m = (arr[:, 0] >= lo) & (arr[:, 0] <= hi)
    smooth = savgol_filter(arr[m, 1], 5, 2)
    idx, props = find_peaks(smooth, prominence=0.0)
    return arr[m, 0][idx], props["prominences"]


# The dispersed samples (TIMELINE 2.8: C_anchor 20, 60, 100 without salt; 140 has
# structure); used only to state what is expected of them.
DISPERSED = {f"chol_{c}_nacl_00_bridge_20" for c in ("020", "060", "100")}


def _loss(tgt, s, **kw):
    q = tgt[:, 0]
    return shift_rmse_loss(tgt[:, :2], np.column_stack([q, s]), Q_RANGE,
                           metric_kwargs=dict(KW, **kw))[0]


# ---------------------------------------------------------------- settings JSON

def test_settings_are_valid_and_defaults_untouched():
    p = PARAMS
    assert p["peak_search_range"] == (0.006, 0.03)
    assert p["peak_prominence"] == 0.45
    assert "dispersed_delta" not in KW      # not used with peak_prominence
    assert p["dispersed_shift"] == 0.5
    assert p["intensity_scale"] == "none"
    # the comparison starts at the higher first q of the two curves
    assert Q_RANGE == (0.0, 0.10)
    assert CFG["metric"] == "shift_rmse"
    assert CFG["datatype"] == "sq" and CFG["trim_tail"] == 0
    # virtual-data campaigns keep the shift_rmse defaults
    assert SHIFT_RMSE_DEFAULTS["peak_search_range"] == (0.006, 0.12)
    assert SHIFT_RMSE_DEFAULTS["dispersed_delta"] == 0.5
    assert SHIFT_RMSE_DEFAULTS["dispersed_shift"] == 0.0
    assert SHIFT_RMSE_DEFAULTS["intensity_scale"] == "asymptote"
    assert SHIFT_RMSE_DEFAULTS["peak_prominence"] is None


def test_target_list_covers_the_bridged_curves():
    """Every S(q) file is either a target or excluded; the conditions written
    in the JSON are those of the file name."""
    names = [t["name"] for t in CFG["targets"]]
    assert len(names) == 19 and len(CFG["excluded"]) == 3 and DISPERSED <= set(names)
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

def test_process_target_synthetic():
    """Every q is kept (no lower bound); non-finite rows and S <= 0 dropped;
    rows sorted; columns kept; input unchanged."""
    q = np.linspace(0.003, 0.05, 200)
    s = np.where(q < 0.012, 2.0, 0.8)
    s[150], s[160] = -0.3, 0.0
    curve = np.column_stack([q, s, 0.1 * np.ones_like(q)])[::-1].copy()
    curve[5, 1] = np.nan
    before = curve.copy()
    out, n_dropped = msp.process_target(curve)
    np.testing.assert_array_equal(curve, before)
    assert n_dropped == 2 and (out[:, 1] > 0).all() and out.shape[1] == 3
    assert np.all(np.diff(out[:, 0]) > 0)
    assert out[0, 0] == q[0] and out.shape[0] == 200 - 3


def test_processed_targets_keep_low_q(targets):
    """The targets start at the first measured q (0.0026-0.0035; 0.0045 for
    C_anchor 140 at 0 mM, measured at one distance), low-q rise included."""
    for name, (arr, _) in targets.items():
        raw = np.load(SQ_DIR / f"{name}_sq.npy")
        assert arr[0, 0] == raw[0, 0] and 0.0025 < arr[0, 0] < 0.0046, name
        assert (arr[:, 1] > 0).all() and arr.shape[1] == 3, name


def test_classification(targets):
    """16 aggregated targets have their first peak at q 0.0105-0.0141 with
    prominence >= 0.58, also the three where the second group is taller
    (C20/10, C60/30, C60/40); the three dispersed targets have no local maximum
    with prominence above 0.22 and are dispersed. 0.45 lies between."""
    for name, (arr, _) in targets.items():
        pk = _first_peak(arr)
        q, prom = _prominences(arr)
        if name in DISPERSED:
            assert pk.dispersed and np.isnan(pk.q1), name
            assert prom.max() < 0.22, name
        else:
            assert not pk.dispersed and pk.n_peaks_found >= 1, name
            assert 0.0104 < pk.q1 < 0.0142, name
            chosen = np.flatnonzero(prom >= PARAMS["peak_prominence"])[0]
            assert abs(q[chosen] - pk.q1) < 5e-4, name
            assert prom[chosen] > 0.58, name
            assert prom[:chosen].max(initial=0.0) < 0.15, name   # 0.137 in the noisy C140/0


def test_taller_second_group_does_not_win(targets):
    """Where the smoothed maximum of the window is in the second group
    (q > 0.02), the first peak is still the one near 0.013."""
    taller = []
    for name, (arr, _) in targets.items():
        pk = _first_peak(arr)
        if not pk.dispersed and pk.s_max > pk.s_peak + 0.05:
            taller.append(name)
            assert pk.q1 < 0.0142, name
    assert {"chol_020_nacl_10_bridge_20", "chol_060_nacl_30_bridge_20",
            "chol_060_nacl_40_bridge_20"} <= set(taller)


# ---------------------------------------------------------------- loss on the targets

def test_flat_curve_loses_on_aggregated_targets(targets):
    """A flat S = 1 must score worse than the target with its log contrast
    doubled or tripled (right spacing, peaks too tall) on every aggregated
    target. On the dispersed targets nothing has a peak, so flat pays no penalty."""
    for name, (arr, _) in targets.items():
        s = arr[:, 1]
        flat = _loss(arr, np.ones_like(s))
        if name in DISPERSED:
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


def test_comparison_starts_at_the_higher_first_q(targets):
    """With compare_q_range starting at 0 the comparison starts at the higher
    of the first q of the two curves."""
    for sim_lo in (0.001, 0.004):
        sim = np.column_stack([np.linspace(sim_lo, 0.2, 800), np.ones(800)])
        for name, (arr, _) in targets.items():
            diag = shift_rmse_loss(arr[:, :2], sim, Q_RANGE, metric_kwargs=KW)[1]
            start = diag["grid_lo"] * diag["x_scale_tgt"]
            assert start == pytest.approx(max(arr[0, 0], sim_lo)), (name, sim_lo)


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
        arr, n_dropped = targets[r["name"]]
        np.testing.assert_array_equal(np.load(committed / r["file"]), arr)
        assert msp._md5(committed / r["file"]) == r["md5"]
        assert msp._md5(SQ_DIR / r["file"]) == r["source_md5"]
        assert (r["q_first"], r["n_points"], r["n_nonpositive_dropped"]) == (arr[0, 0], len(arr), n_dropped)
        ds = Dataset(id=r["name"], exp_path=committed / r["file"], datatype=CFG["datatype"])
        np.testing.assert_array_equal(ds.load_exp_curve(trim_tail=CFG["trim_tail"]), arr[:, :2])


def test_write_targets_never_overwrites_the_measured_files():
    with pytest.raises(ValueError, match="folder of the measured"):
        msp.write_targets(CONFIG, SQ_DIR)
