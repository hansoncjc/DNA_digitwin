"""R7.1j long reruns: points, windows, and one point with a fake simulation."""
import importlib.util
import json
import sys
from pathlib import Path

import gsd.hoomd
import numpy as np
import pytest

import scattering
import simulation
from mapping import load_mapping

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"
sys.path.insert(0, str(CAMPAIGNS / "r7.1j-hs-s2-long"))
import long_config as r71j  # noqa: E402
import run_long  # noqa: E402

RUNS = {"g54": "r7.1g-onestep-hs-s2", "h86": "r7.1h-onestep-hs-s2-lam0", "i67": "r7.1i-onestep-hs-s2-lam2"}


def _config(folder):
    spec = importlib.util.spec_from_file_location("cfg_" + folder[:5].replace(".", ""),
                                                  CAMPAIGNS / "inverse" / folder / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CONFIG


def _write_gsd(path, n_frames, n=40, L=10.0):
    rng = np.random.default_rng(0)
    with gsd.hoomd.open(str(path), "w") as traj:
        for k in range(n_frames):
            f = gsd.hoomd.Frame()
            f.configuration.step = 50000 * k
            f.configuration.box = [L, L, L, 0, 0, 0]
            f.particles.N = n
            f.particles.position = rng.uniform(-L / 2, L / 2, (n, 3)).astype(np.float32)
            traj.append(f)


def test_points_are_the_mapped_conditions_of_the_source_runs():
    assert [p["id"] for p in r71j.POINTS] == list(RUNS)
    for p in r71j.POINTS:
        cfg = _config(RUNS[p["id"]])
        out = load_mapping(cfg["mapping"]).apply(p["conditions"])
        for k in ("r0", "U0", "n", "m"):
            assert p[k] == pytest.approx(out[k], rel=1e-12), (p["id"], k)
        assert Path(cfg["target"]).resolve() == r71j.TARGET.resolve()
        assert (cfg["N"], cfg["density"]) == (r71j.N, r71j.DENSITY)
        assert cfg.get("metric_kwargs", {}) == p["metric_kwargs"]


def test_twice_the_default_length():
    import inspect
    assert r71j.STEPS == 2 * inspect.signature(simulation.run_simulation).parameters["steps"].default
    assert r71j.N_FRAMES == r71j.STEPS // 50_000


def test_windows_are_the_forward_model_frames():
    sys.path.insert(0, str(CAMPAIGNS / "inverse" / "analysis"))
    import structure_metrics as sm
    assert r71j.WINDOWS["f350_445"] == sm.select_frames(450, *sm.FORWARD_FRAMES)
    assert r71j.WINDOWS["f800_895"] == sm.select_frames(900, *sm.FORWARD_FRAMES)


def test_frame_list_gives_the_default_window_sq(tmp_path):
    """Real saxs-fft (small grid): the list is 'last:100', step 5 of 900 frames."""
    pytest.importorskip("saxsfft")
    g = tmp_path / "DNA_assembly_x.gsd"
    _write_gsd(g, 900)
    kw = dict(N_grid=32, trim=slice(1, -1))
    a = scattering.convert_to_SAXS_fft(str(tmp_path / "a"), path=str(g), **kw)
    b = scattering.convert_to_SAXS_fft(str(tmp_path / "b"), path=str(g),
                                       frames=r71j.WINDOWS["f800_895"], step=1, **kw)
    c = scattering.convert_to_SAXS_fft(str(tmp_path / "c"), path=str(g),
                                       frames=r71j.WINDOWS["f350_445"], step=1, **kw)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_list_reports_no_failure(capsys):
    assert run_long.list_points() == 0
    assert "3 points, 0 failed" in capsys.readouterr().out


@pytest.fixture
def fake(monkeypatch):
    target = np.load(r71j.TARGET)
    seen = {"frames": []}

    def fake_sim(density, U_0, r0, n, m, outdir, *, seed=42, **kw):   # seed as run_simulation
        seen.update(density=density, U_0=U_0, r0=r0, n=n, m=m, kw=kw)
        _write_gsd(Path(outdir) / "DNA_assembly_1.gsd", seen.get("n_frames", 900), n=2)
        return {"rmax": 3.0}

    def fake_saxs(save_dir, path=None, frames=None, step=None):
        assert Path(path).exists() and Path(path).parent == Path(save_dir)
        seen["frames"].append((Path(save_dir).name, frames, step))
        d = Path(save_dir) / "S(q)_data"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "average_structure_factor.npy", target)    # the target itself: loss 0

    monkeypatch.setattr(simulation, "run_simulation", fake_sim)
    monkeypatch.setattr(scattering, "convert_to_SAXS_fft", fake_saxs)
    return seen


def test_run_one_with_fake_simulation(tmp_path, fake):
    run_long.run_one(2, tmp_path)
    p = r71j.POINTS[2]
    assert (fake["U_0"], fake["r0"], fake["n"], fake["m"]) == (p["U0"], p["r0"], p["n"], p["m"])
    assert fake["density"] == 0.005
    assert fake["kw"] == {"N": 5000, "plot": False, "steps": 45_000_000}
    assert fake["frames"] == [(k, v, 1) for k, v in r71j.WINDOWS.items()]
    d = tmp_path / "i67" / "d0"
    for w in r71j.WINDOWS:
        diag = json.loads((d / w / "shift_rmse_diagnostics.json").read_text())
        assert diag["m4"] == pytest.approx(0.0, abs=1e-12) and diag["lambda_shift"] == 2.0
        assert not list((d / w).glob("*.gsd"))
    rec = json.loads((d / "point_params.json").read_text())
    assert rec["seed"] == 42 and rec["target_md5"] == r71j.TARGET_MD5 and "sim_result" in rec

    with pytest.raises(FileExistsError, match="already holds"):
        run_long.run_one(2, tmp_path)
    run_long.run_one(2, tmp_path, score_only=True)
    assert len(fake["frames"]) == 4 and len(list(d.glob("*.gsd"))) == 1


def test_short_trajectory_is_refused(tmp_path, fake):
    fake["n_frames"] = 450
    with pytest.raises(RuntimeError, match="450 frames, expected 900"):
        run_long.run_one(0, tmp_path)
    assert fake["frames"] == []
