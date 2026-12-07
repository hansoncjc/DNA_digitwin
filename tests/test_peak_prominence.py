"""shift_rmse ``peak_prominence`` (TIMELINE 2.6): the first-peak rule for
measured targets, and proof that the default (None) path is unchanged.

``peak_prominence_reference.json`` holds the losses and first peaks of the
cases below, computed with metrics.py at ``ad679c9`` (before the option
existed) on the local Mac. The default path must reproduce them: flags,
counts and None exactly, floats to a relative 1e-12. Another numpy / scipy
build changes the last digit (hyak, 2026-12-06: relative differences of
about 1e-16), a change of the code far more.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import metrics as M
from shift_rmse_curves import crystal_curve, flat_curve, fluid_curve, gas_curve

REFERENCE = json.loads((Path(__file__).resolve().parent / "peak_prominence_reference.json").read_text())

CURVES = {
    "crystal": lambda: crystal_curve(),
    "crystal_q0145": lambda: crystal_curve(q1=0.0145, amp=6.0, plateau=0.8, noise=0.03, seed=2),
    "fluid": lambda: fluid_curve(),
    "fluid_noisy": lambda: fluid_curve(q1=0.025, noise=0.03, seed=3),
    "gas": lambda: gas_curve(),
    "flat": lambda: flat_curve(),
}
KWARGS = {
    "default": {},
    "measured_2_1": {"intensity_scale": "none", "peak_search_range": [0.006, 0.03],
                     "dispersed_delta": 0.2, "dispersed_shift": 0.5},
    "fallback": {"no_peak": "fallback", "dispersed_shift": 0.3},
}
Q_RANGES = {"none": None, "window": [0.004, 0.08]}
PAIRS = [("crystal", "crystal_q0145"), ("crystal", "fluid"), ("fluid", "fluid_noisy"),
         ("crystal", "gas"), ("gas", "crystal"), ("gas", "gas"), ("crystal", "flat"),
         ("fluid", "crystal")]


def _float_or_none(v):
    return None if not np.isfinite(v) else float(v)


def _same(got, ref):
    """Element-wise: bool, int and None equal; floats to a relative 1e-12."""
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        if isinstance(r, float) and not isinstance(g, bool):
            if g != pytest.approx(r, rel=1e-12, abs=1e-15):
                return False
        elif g != r or type(g) is not type(r):
            return False
    return True


# ---------------------------------------------------------------- default path unchanged

def test_default_is_none_and_validated():
    assert M.SHIFT_RMSE_DEFAULTS["peak_prominence"] is None
    assert M.shift_rmse_params({})["peak_prominence"] is None
    assert M.shift_rmse_params({"peak_prominence": "0.45"})["peak_prominence"] == 0.45
    for bad in (0, -0.1):
        with pytest.raises(ValueError, match="peak_prominence"):
            M.shift_rmse_params({"peak_prominence": bad})


@pytest.mark.parametrize("kw_name", sorted(KWARGS))
def test_default_path_first_peaks_match_reference(kw_name):
    p = M.shift_rmse_params(KWARGS[kw_name])
    for name, make in CURVES.items():
        pk = M.detect_first_peak(M._sanitize_curve(make()), search_range=p["peak_search_range"],
                                 prominence_frac=p["prominence_frac"],
                                 dispersed_delta=p["dispersed_delta"])
        got = [_float_or_none(v) for v in (pk.q1, pk.s_peak, pk.s_max, pk.baseline, pk.fwhm_points)]
        assert _same(got + [pk.n_peaks_found, pk.dispersed], REFERENCE["peak"][f"{kw_name}|{name}"]), name


@pytest.mark.parametrize("kw_name", sorted(KWARGS))
def test_default_path_losses_match_reference(kw_name):
    """Loss, M4, spacing term, both q1, both dispersed flags and the resampled
    log curves are identical; cases that failed still fail."""
    for q_name, q_range in Q_RANGES.items():
        for a, b in PAIRS:
            key = f"{kw_name}|{q_name}|{a}|{b}"
            ref = REFERENCE["loss"][key]
            if ref == "MetricFailed":
                with pytest.raises(M.MetricFailed):
                    M.shift_rmse_loss(CURVES[a](), CURVES[b](), q_range, metric_kwargs=KWARGS[kw_name])
                continue
            loss, d, _, log_e, log_s = M.shift_rmse_loss(CURVES[a](), CURVES[b](), q_range,
                                                          metric_kwargs=KWARGS[kw_name])
            got = [loss, d["m4"], d["shift_term"], d["q1_tgt"], d["q1_sim"], d["dispersed_tgt"],
                   d["dispersed_sim"], float(np.sum(log_e)), float(np.sum(log_s))]
            assert _same(got, ref), key
            assert d["params"]["peak_prominence"] is None


# ---------------------------------------------------------------- the prominence rule

Q = np.linspace(0.0025, 0.10, 600)


def _measured_like(first=0.6, second=0.9, upturn=3.0):
    """Low-q rise, correlation hole, first peak at 0.0133, a valley at 0.019
    and a taller second group at 0.026 (the shape of the measured curves with
    group 2 above peak 1)."""
    s = (1.0 + upturn * np.exp(-Q / 0.0015)
         - 0.5 * np.exp(-0.5 * ((Q - 0.008) / 0.002) ** 2)
         + first * np.exp(-0.5 * ((Q - 0.0133) / 0.0012) ** 2)
         - 0.4 * np.exp(-0.5 * ((Q - 0.019) / 0.0015) ** 2)
         + second * np.exp(-0.5 * ((Q - 0.026) / 0.0015) ** 2))
    return np.column_stack([Q, s])


def _peak(curve, **kw):
    return M.detect_first_peak(curve, search_range=(0.006, 0.03), **kw)


def test_prominence_takes_the_first_peak_not_the_tallest():
    curve = _measured_like()
    new = _peak(curve, peak_prominence=0.45)
    assert not new.dispersed and abs(new.q1 - 0.0133) < 2e-4
    # s_max is reported, and it is the second group, not the first peak
    assert new.s_max > new.s_peak


def test_low_q_rise_is_not_a_peak():
    """The rise falls monotonically into the window: with no peak in the
    window the curve is dispersed, however high the rise is."""
    s = 1.0 + 6.0 * np.exp(-Q / 0.0025)
    pk = _peak(np.column_stack([Q, s]), peak_prominence=0.45)
    assert pk.dispersed and np.isnan(pk.q1)
    assert pk.s_max - 1.0 > 0.5          # the s_max rule would not call it dispersed


def test_threshold_separates_weak_bump_from_peak():
    """A bump of the size found in curves with no structure (about 0.2) is
    dispersed. A first peak only 0.35 above 1 is found, because prominence is
    measured from the valleys on both sides (here about 0.7), not from 1."""
    q = Q
    bump = 1.0 + 0.2 * np.exp(-0.5 * ((q - 0.027) / 0.0015) ** 2)
    assert _peak(np.column_stack([q, bump]), peak_prominence=0.45).dispersed
    weak_hole_peak = _measured_like(first=0.35, second=0.0, upturn=0.0)
    pk = _peak(weak_hole_peak, peak_prominence=0.45)
    assert not pk.dispersed and abs(pk.q1 - 0.0133) < 2e-4
    assert pk.s_peak - 1.0 < 0.4


def test_loss_with_prominence_rule():
    """Both curves use the same rule; a dispersed simulation against a peaked
    target pays dispersed_shift, two dispersed curves pay nothing."""
    kw = {"peak_prominence": 0.45, "dispersed_shift": 0.5, "intensity_scale": "none",
          "peak_search_range": (0.006, 0.03)}
    tgt = _measured_like()
    gas = np.column_stack([Q, np.ones_like(Q)])
    loss, d, *_ = M.shift_rmse_loss(tgt, gas, (0.0, 0.10), metric_kwargs=kw)
    assert d["dispersed_sim"] and not d["dispersed_tgt"] and d["shift_term"] == 0.5
    loss, d, *_ = M.shift_rmse_loss(gas, gas, (0.0, 0.10), metric_kwargs=kw)
    assert d["dispersed_tgt"] and d["dispersed_sim"] and d["shift_term"] == 0.0 and loss == 0.0
    loss, d, *_ = M.shift_rmse_loss(tgt, tgt, (0.0, 0.10), metric_kwargs=kw)
    assert d["aligned"] and loss == pytest.approx(0.0, abs=1e-12)
    assert d["params"]["peak_prominence"] == 0.45
