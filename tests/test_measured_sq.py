"""Measured S(q) of the Huat room-temperature collection
(Experimental_Data/Huat/SAXS_data_rt_Collection/Sq_measured, TIMELINE 2.2;
P(q) from the silica + DOPC reference since TIMELINE 2.5 / 2.6).

The file checks need only numpy; the extraction checks need sasmodels and bumps
and are skipped without them."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import savgol_filter

COLLECTION = Path(__file__).resolve().parents[1] / "Experimental_Data" / "Huat" / "SAXS_data_rt_Collection"
SQ_DIR = COLLECTION / "Sq_measured"
REFERENCE = SQ_DIR / "reference" / "Silica_DOPC_SAXS.npy"
REFERENCE_MD5 = "7c4720379f31d43d99200360c120c24f"   # as copied from silica_lipid_DNA
FLAGGED = "chol_140_nacl_00_bridge_20"


def _raw(name):
    """Raw [q, I, sigma] with the filter and order of measured_sq.load_iq."""
    a = np.asarray(np.load(COLLECTION / f"{name}.npy"), dtype=float)
    q, i, s = a[:, 0], a[:, 1], a[:, 2]
    keep = np.isfinite(q) & np.isfinite(i) & np.isfinite(s) & (q > 0) & (i > 0) & (s > 0)
    o = np.argsort(q[keep])
    return q[keep][o], i[keep][o], s[keep][o]


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def meta():
    return json.loads((SQ_DIR / "fit.json").read_text())


# ---------------------------------------------------------------- files (numpy only)

def test_sample_and_reference_sets(meta):
    raw = sorted(p.stem for p in COLLECTION.glob("*.npy"))
    assert len(raw) == 42
    bridged = [n for n in raw if not n.endswith("_bridge_00")]
    assert len(bridged) == 22
    assert sorted(meta["samples"]) == bridged
    assert meta["formfactor"]["reference"]["file"] == REFERENCE.name
    assert sorted(p.name for p in SQ_DIR.glob("*_sq.npy")) == [f"{n}_sq.npy" for n in bridged]


def test_settings_in_fit_json(meta):
    ff = meta["formfactor"]
    assert ff["window"] == [0.015, 0.16]
    assert meta["norm_window"] == [0.033, 0.12]
    assert meta["rel_floor"] == 0.03
    assert meta["columns"] == ["q (1/A)", "S", "sigma_S"]
    # silica + DOPC sphere (TIMELINE 2.5): R 127.734 A, pd 0.13375
    assert ff["radius_A"] == pytest.approx(127.73, abs=0.01)
    assert ff["pd"] == pytest.approx(0.1338, abs=1e-4)
    flagged = [n for n, r in meta["samples"].items() if r["flag"]]
    assert flagged == [FLAGGED]


def test_inputs_unchanged(meta):
    for name, row in meta["samples"].items():
        assert _md5(COLLECTION / f"{name}.npy") == row["input_md5"], name
    ref = meta["formfactor"]["reference"]
    assert _md5(REFERENCE) == ref["input_md5"] == REFERENCE_MD5


def test_sq_files_match_raw(meta):
    """Full q grid of the raw curve; S and sigma_S share one denominator c*P > 0:
    (I - B) * sigma_S == S * sigma."""
    for name, row in meta["samples"].items():
        q, i, s = _raw(name)
        sq = np.load(SQ_DIR / f"{name}_sq.npy")
        assert sq.shape == (q.size, 3), name
        assert row["n_points"] == q.size
        np.testing.assert_array_equal(sq[:, 0], q)
        assert np.all(np.isfinite(sq)) and np.all(sq[:, 2] > 0), name
        np.testing.assert_allclose((i - row["background_B"]) * sq[:, 2], sq[:, 1] * s,
                                   rtol=1e-9, atol=1e-12, err_msg=name)


def test_group2_above_peak1(meta):
    """Smoothed maximum in q 0.02-0.0335 above that in 0.006-0.02 (2.2 / 2.5
    definition: 2.5e-4 grid, Savitzky-Golay 7, 2): 4 of the 21 usable curves
    with this P(q), the curves named in TIMELINE 2.5."""
    grid = np.arange(0.004, 0.12, 2.5e-4)
    above = []
    for name, row in meta["samples"].items():
        if row["flag"]:
            continue
        sq = np.load(SQ_DIR / f"{name}_sq.npy")
        s = savgol_filter(np.interp(grid, sq[:, 0], sq[:, 1]), 7, 2)
        if s[(grid >= 0.02) & (grid < 0.0335)].max() > s[(grid >= 0.006) & (grid < 0.02)].max():
            above.append(name)
    assert sorted(above) == ["chol_020_nacl_10_bridge_20", "chol_020_nacl_20_bridge_20",
                             "chol_060_nacl_30_bridge_20", "chol_060_nacl_40_bridge_20"]


# ---------------------------------------------------------------- extraction (sasmodels, bumps)

@pytest.fixture(scope="module")
def ms():
    pytest.importorskip("sasmodels")
    pytest.importorskip("bumps")
    spec = importlib.util.spec_from_file_location("measured_sq", SQ_DIR / "measured_sq.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R, PD = 127.73, 0.1338
Q = np.linspace(0.003, 0.15, 400)


def test_form_factor_is_one_at_low_q(ms):
    """P -> 1 as q -> 0 and follows Guinier, P ~ exp(-q^2 Rg^2 / 3) with
    Rg^2 = (3/5) <R^8>/<R^6> for a polydisperse sphere (volume^2 weighted);
    at q = 0.003, qR = 0.38 already, so P is about 0.97 there, not 1."""
    q0 = np.array([1e-5, 1e-4])
    assert ms.form_factor(q0, R, PD) == pytest.approx(np.ones(2), rel=1e-3)
    r = R * (1 + PD * np.linspace(-3, 3, 2001))
    w = np.exp(-0.5 * ((r - R) / (PD * R)) ** 2)
    rg2 = 0.6 * np.sum(w * r ** 8) / np.sum(w * r ** 6)
    q = np.array([0.002, 0.003])
    assert ms.form_factor(q, R, PD) == pytest.approx(np.exp(-q ** 2 * rg2 / 3), rel=2e-3)
    p = ms.form_factor(Q, R, PD)
    assert np.all(np.diff(p[Q < 0.02]) < 0)


def test_normalize_recovers_c_and_b(ms):
    c, b = 0.15, 0.03
    i = c * ms.sphere_iq(Q, R, PD) + b
    c_fit, b_fit, _ = ms.normalize_one(Q, i, 0.01 * i, R, PD)
    assert c_fit == pytest.approx(c, rel=1e-3)
    assert b_fit == pytest.approx(b, rel=1e-3)


def test_extract_sq_round_trip(ms):
    s_true = 1 + 0.8 * np.exp(-((Q - 0.0135) / 0.002) ** 2)
    c, b = 0.15, 0.03
    i = c * ms.sphere_iq(Q, R, PD) * s_true + b
    out = ms.extract_sq(Q, i, 0.01 * i, R, PD, c, b)
    np.testing.assert_allclose(out[:, 1], s_true, rtol=1e-9)
    np.testing.assert_array_equal(out[:, 0], Q)


def test_regenerate_matches_files(ms, meta, tmp_path):
    """Rerunning the script gives the committed fit and S(q) (q <= 0.12, where S is not
    near zero; tolerance allows other sasmodels / bumps builds)."""
    new = ms.main(["--data", str(COLLECTION), "--out", str(tmp_path)])
    assert new["formfactor"]["reference"]["input_md5"] == meta["formfactor"]["reference"]["input_md5"]
    assert new["formfactor"]["radius_A"] == pytest.approx(meta["formfactor"]["radius_A"], rel=1e-4)
    assert new["formfactor"]["pd"] == pytest.approx(meta["formfactor"]["pd"], rel=1e-3)
    for name, row in meta["samples"].items():
        assert new["samples"][name]["scale_c"] == pytest.approx(row["scale_c"], rel=1e-3), name
        old, got = np.load(SQ_DIR / f"{name}_sq.npy"), np.load(tmp_path / f"{name}_sq.npy")
        m = old[:, 0] <= 0.12
        np.testing.assert_allclose(got[m, 1], old[m, 1], rtol=1e-3, atol=1e-3, err_msg=name)
