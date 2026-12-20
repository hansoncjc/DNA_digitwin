"""TIMELINE 2.10 low-U0 check: points, recorder, and one point with a fake simulation."""
import inspect
import itertools
import json
import sys
from pathlib import Path

import gsd.hoomd
import numpy as np
import pytest

import scattering
import simulation
from datasets import physics_map

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"
sys.path.insert(0, str(CAMPAIGNS / "low-u0-check"))
import low_u0_config as cfg  # noqa: E402
import run_low_u0 as run  # noqa: E402

MAIN = cfg.POINTS[:7]


def test_points():
    assert [p["id"] for p in cfg.POINTS] == [
        "best_U0.17", "soft_U0.17", "best_U0.35", "soft_U0.35", "best_U0.5", "soft_U0.5",
        "soft_U0.17_tail0.01", "ref0a"]
    assert [p["criterion"] for p in cfg.POINTS] == [True] * 6 + [False] * 2
    default = inspect.signature(simulation.run_simulation).parameters["steps"].default
    assert all(p["steps"] == default == cfg.STEPS for p in MAIN)
    for p in MAIN:
        assert p["A"] * cfg.C_ANCHOR / 100 == pytest.approx(p["U0"])
    assert MAIN[0]["A"] == pytest.approx(cfg.BOX["A"]["bounds"][0])   # lowest U0 of the R4.1a box
    assert run.list_points() == 0


def test_best_is_r41a_eval_34():
    # n, m, r0 of eval 34 at 20 bp, R4.1a bo_trajectory.csv
    p = cfg.POINTS[0]
    assert (p["r0"], p["n"], p["m"]) == pytest.approx(
        (2.247308347148016, 13.599568397511671, 7.206905501070399), rel=1e-12)


def test_soft_is_the_softest_corner_at_20_bp():
    energies = {}
    for k, a_m, delta in itertools.product(*(cfg.BOX[c]["bounds"] for c in ("k", "a_m", "delta"))):
        p = physics_map(cfg.L_BRIDGE, cfg.C_ANCHOR, cfg.C_NACL, k=k, a_m=a_m, delta=delta, A=0.85, K_s=0.0)
        energies[(k, a_m, delta)] = run.core_energy({**p}, 0.5 * p["r0"])
    soft = cfg.SHAPES["soft"]
    assert min(energies, key=energies.get) == (soft["k"], soft["a_m"], soft["delta"])
    assert min(energies.values()) == pytest.approx(31.7, abs=0.05)


def test_the_seventh_run_changes_only_the_cutoff():
    a, b = cfg.POINTS[1], cfg.POINTS[6]
    assert b["run_kwargs"] == {"tail_energy_cut": 0.01}
    assert all(a[k] == b[k] for k in ("U0", "r0", "n", "m", "steps", "pair_period"))
    ba, bb = run.bounds(a), run.bounds(b)
    assert ba["rmin"] == bb["rmin"] and ba["rmax"] < bb["rmax"] < bb["L"] / 2


class _P:
    def __init__(self, position):
        self.position = position


class _System:
    def __init__(self, x):
        self.particles = [_P(tuple(r)) for r in x]


class _FakeHoomd:
    """Keeps the callback that would be attached to HOOMD."""
    def __init__(self):
        self.calls = []
        self.analyze = self

    def callback(self, callback, period, phase):
        self.calls.append((callback, period, phase))


def test_recorder_calls_the_original_and_counts_pairs(tmp_path, monkeypatch):
    fake, logged = _FakeHoomd(), []

    def original(filename, period, log_max_force, system, phase=0):
        logged.append((filename, period, log_max_force, phase))
        return "logger"

    monkeypatch.setattr(simulation, "hoomd", fake)
    monkeypatch.setattr(simulation, "_attach_thermo_log", original)
    system = _System([[0, 0, 0], [2.0, 0, 0], [-4.9, 3, 3]])
    path = tmp_path / "close_pairs.csv"
    with run.pair_recorder(path, 100, 1.0, 10.0, 1e-3) as stats:
        out = simulation._attach_thermo_log("e.csv", period=5000, log_max_force=False,
                                            system=system, phase=-1)
        (record, period, phase), = fake.calls
        for step, x in ((10000, 2.0), (10100, 0.8), (10200, 0.9), (10300, 1.5), (10400, 0.95)):
            system.particles[1].position = (x, 0, 0)
            record(step)
    assert out == "logger" and logged == [("e.csv", 5000, False, -1)]
    assert (period, phase) == (100, -1)
    assert simulation._attach_thermo_log is original
    assert stats["attached"] == 1 and stats["n_samples"] == 5
    s = run.pair_summary(path, r0=2.0)
    assert (s["n_samples"], s["n_positive_samples"], s["n_visits"], s["longest_visit_samples"]) == (5, 3, 2, 2)
    assert s["min_pair_distance_step0"] == 2.0 and s["min_pair_distance_run"] == pytest.approx(0.8)
    assert s["min_pair_distance_over_r0"] == pytest.approx(0.4) and s["tau_of_min"] == pytest.approx(0.1)


def test_run_simulation_attaches_the_thermo_log_once_at_production_start():
    """The recorder relies on this call; keyword ``system`` included."""
    src = inspect.getsource(simulation.run_simulation)
    assert src.count("_attach_thermo_log(") == 2
    dense, production = src.split("_attach_thermo_log(")[1:]
    assert "if transient_log_init_steps or transient_log_steps:" in src.split("_attach_thermo_log(")[0]
    assert "system=system" in production.split(")")[0]


def _fake_run(x_of_step, attach=True):
    def fake(*, density, U_0, r0, n, m, outdir, N, plot, steps, **kwargs):
        system = _System([[0, 0, 0], [x_of_step(0), 0, 0], [-40, 3, 3]])
        if attach:
            simulation._attach_thermo_log(outdir + "/potential_energy.csv", period=5000,
                                          log_max_force=False, system=system, phase=-1)
            record, period, _ = simulation.hoomd.calls[-1]
            for s in range(0, steps, period):
                system.particles[1].position = (x_of_step(s), 0, 0)
                record(10000 + s)
        with gsd.hoomd.open(outdir + "/DNA_assembly_1.gsd", "w") as t:
            for s in range(0, steps, 50_000):
                f = gsd.hoomd.Frame()
                f.configuration.step = s
                f.particles.N = 1
                f.particles.position = [[0, 0, 0]]
                f.configuration.box = [100, 100, 100, 0, 0, 0]
                t.append(f)
        return {"rmax": 3.5}
    return fake


@pytest.fixture
def fakes(monkeypatch):
    def setup(x_of_step, peak=0.0, attach=True):
        q = np.linspace(0.002, 0.1, 400)
        s = 1.0 + peak * np.exp(-0.5 * ((q - 0.013) / 0.001) ** 2)

        def sq(save_dir, path=None):
            out = Path(save_dir) / "S(q)_data"
            out.mkdir(exist_ok=True)
            np.save(out / "average_structure_factor.npy", np.column_stack([q, s]))

        monkeypatch.setattr(simulation, "hoomd", _FakeHoomd())
        monkeypatch.setattr(simulation, "_attach_thermo_log", lambda *a, **k: None)
        real = simulation.run_simulation
        fake = _fake_run(x_of_step, attach)
        fake.__signature__ = inspect.signature(real)
        monkeypatch.setattr(simulation, "run_simulation", fake)
        monkeypatch.setattr(scattering, "convert_to_SAXS_fft", sq)
        monkeypatch.setitem(cfg.POINTS[1], "steps", 200_000)
    return setup


@pytest.mark.parametrize("x_min, peak, passed", [(1.5, 0.0, True), (1.0, 0.0, False),
                                                 (1.5, 1.0, False), (1.5, 0.3, True)])
def test_pass_rule(tmp_path, fakes, x_min, peak, passed):
    fakes(lambda s: x_min if s == 70_000 else 2.0, peak)
    r = run.run_one(1, tmp_path)
    on_disk = json.loads((tmp_path / "soft_U0.17" / "result.json").read_text())
    assert on_disk["passed"] is r["passed"] is passed
    assert r["no_pair_below_rmin"] is (x_min > 1.21) and r["no_first_peak"] is (peak < 0.45)
    assert r["pairs"]["n_samples"] == 2000
    with pytest.raises(FileExistsError):
        run.run_one(1, tmp_path)
    assert run.run_one(1, tmp_path, score_only=True)["passed"] is passed


def test_a_shortened_run_is_not_judged(tmp_path, fakes):
    fakes(lambda s: 2.0)
    assert run.run_one(1, tmp_path, steps=100_000)["passed"] is None


def test_a_run_without_the_recorder_fails(tmp_path, fakes):
    fakes(lambda s: 2.0, attach=False)
    with pytest.raises(RuntimeError, match="attached 0 times"):
        run.run_one(1, tmp_path)
