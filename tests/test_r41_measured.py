"""R4.1a / R4.1b (TIMELINE 2.3): settings read from the measured data set's
JSON, the two campaigns' targets and A boxes, startup checks on the repo
targets, and both objective paths (stub simulation, stub botorch, stub
launcher)."""
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

import bo
from datasets import check_mapped_params, physics_map
from measured_scattering_processing import load_config
from metrics import shift_rmse_params
from parallel import submit_parallel as sp
from shift_rmse_curves import crystal_curve
from test_batch_bo import fake_botorch  # noqa: F401

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"
sys.path.insert(0, str(CAMPAIGNS / "r4.1-measured-all"))
import r41_config as r41  # noqa: E402
import run_r41  # noqa: E402

sys.path.insert(0, str(CAMPAIGNS / "r3.2-physics-validate"))
import train_config as r32  # noqa: E402

R32_BEFORE = copy.deepcopy(r32.PARAM_CFG)


# ------------------------------------------------------------------ config

def test_settings_are_the_json_s():
    data = load_config(r41.TARGETS_CONFIG)
    assert r41.METRIC_KWARGS == data["metric_kwargs"]
    assert (r41.METRIC, r41.DATATYPE, r41.TRIM_TAIL) == (data["metric"], "sq", 0)
    assert r41.COMPARE_Q_RANGE == (0.0, 0.1) == tuple(data["compare_q_range"])
    p = shift_rmse_params(r41.METRIC_KWARGS)
    assert p["peak_prominence"] == 0.45 and p["dispersed_shift"] == 0.5
    assert p["intensity_scale"] == "none" and p["peak_search_range"] == (0.006, 0.03)
    assert (r41.BO_SEED, r41.MAX_EVALS) == (0, 100)


def test_targets_of_each_campaign():
    names = [t["name"] for t in load_config(r41.TARGETS_CONFIG)["targets"]]
    a, b = r41.targets("a"), r41.targets("b")
    assert [t["name"] for t in b] == names and len(b) == 18
    assert [t["name"] for t in a] == [n for n in names if not n.startswith("chol_020_")]
    assert len(a) == 16
    # the same target has the same id in both campaigns
    ids_b = {t["name"]: t["id"] for t in b}
    assert all(ids_b[t["name"]] == t["id"] for t in a)
    assert [t["id"] for t in b] == [f"d{i}" for i in range(18)]
    for c in r41.CAMPAIGNS.values():
        assert set(c["smoke_ids"]) <= {t["id"] for t in b}
    assert ids_b["chol_020_nacl_00_bridge_20"] in r41.CAMPAIGNS["b"]["smoke_ids"]


def test_a_and_b_differ_only_in_targets_and_A():
    a, b = r41.CAMPAIGNS["a"], r41.CAMPAIGNS["b"]
    assert a["param_cfg"]["A"] == {"bounds": (0.85, 5.0), "init": 2.0}
    assert b["param_cfg"]["A"] == {"bounds": (2.5, 5.0), "init": 3.0}
    for c in (a, b):
        assert {k: v for k, v in c["param_cfg"].items() if k != "A"} == {
            k: v for k, v in r32.PARAM_CFG.items() if k != "A"}
    assert r32.PARAM_CFG == R32_BEFORE                    # R3.2 not changed
    assert (a["partition"], b["partition"]) == ("gpu-a40", "ckpt-g2")


@pytest.mark.parametrize("campaign", ["a", "b"])
def test_the_whole_box_maps_inside_the_limits(campaign):
    c = r41.CAMPAIGNS[campaign]
    init = {k: v["init"] for k, v in c["param_cfg"].items()}
    for t in r41.targets(campaign):
        p = physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **init)
        check_mapped_params(p["U0"], p["n"], p["m"])
        assert run_r41.box_fraction(c["param_cfg"], t, n=256) == 1.0
    # the corners where U0 is smallest are inside; since TIMELINE 2.10 (U0 >= 0.17, energy
    # limit at 0.5 r0) the R3.2 box is inside for C_anchor 20 at 0 mM too
    lo = {k: v["bounds"][0] for k, v in c["param_cfg"].items()}
    for t in r41.targets(campaign):
        p = physics_map(t["L_bridge"], t["C_anchor"], t["C_NaCl"], **lo)
        check_mapped_params(p["U0"], p["n"], p["m"])
    c20 = next(t for t in r41.targets("b") if t["name"] == "chol_020_nacl_00_bridge_20")
    assert run_r41.box_fraction(r32.PARAM_CFG, c20, n=256) == 1.0


# ------------------------------------------------------------------ startup checks

@pytest.mark.parametrize("campaign,n,dispersed", [
    ("a", 16, {"d2", "d7"}), ("b", 18, {"d0", "d2", "d7"})])
def test_startup_checks_pass_on_the_repo_targets(campaign, n, dispersed, tmp_path, monkeypatch):
    monkeypatch.setattr(run_r41, "box_fraction", lambda cfg, t, n=0: 1.0)   # tested above
    out = tmp_path / "out"
    run_r41.main(["--campaign", campaign, "--out", str(out), "--check-only", "--mc-dfm-root", ""])
    rep = json.loads((out / "r41_startup_checks.json").read_text())
    assert rep["problems"] == [] and len(rep["targets"]) == n
    assert rep["metric_kwargs"]["peak_prominence"] == 0.45
    assert rep["compare_q_range"] == [0.0, 0.1]
    assert {r["id"] for r in rep["targets"] if r["dispersed"]} == dispersed
    for r in rep["targets"]:
        assert r["dispersed"] or 0.0105 < r["q1"] < 0.0142
        assert r["q_first"] < 0.0036                      # low q kept


def test_startup_checks_use_peak_prominence(tmp_path, monkeypatch):
    """A target with a low-q rise and a weak bump: dispersed by prominence 0.45,
    peaked by the default s_max rule; the check must report it dispersed."""
    monkeypatch.setattr(run_r41, "box_fraction", lambda cfg, t, n=0: 1.0)
    q = np.linspace(0.0028, 0.13, 450)
    s = 1.0 + 3.0 * np.exp(-q / 0.003) + 0.5 * np.exp(-0.5 * ((q - 0.013) / 0.002) ** 2)
    folder = tmp_path / "targets"
    folder.mkdir()
    rows = r41.targets("a")
    for t in rows:
        np.save(folder / t["file"], np.column_stack([q, s]))
    md5 = {t["file"]: run_r41.md5(folder / t["file"]) for t in rows}
    monkeypatch.setattr(r41, "targets", lambda c: [dict(t, md5=md5[t["file"]]) for t in rows])
    out = tmp_path / "out"
    run_r41.main(["--campaign", "a", "--targets", str(folder), "--out", str(out), "--check-only",
                  "--mc-dfm-root", ""])
    rep = json.loads((out / "r41_startup_checks.json").read_text())
    assert all(r["dispersed"] for r in rep["targets"])


def test_startup_checks_fail_on_md5(tmp_path, monkeypatch):
    monkeypatch.setattr(run_r41, "box_fraction", lambda cfg, t, n=0: 1.0)
    folder = tmp_path / "targets"
    shutil.copytree(r41.TARGET_DIR, folder)
    arr = np.load(folder / "chol_060_nacl_10_bridge_20_sq.npy")
    arr[5, 1] *= 1.01
    np.save(folder / "chol_060_nacl_10_bridge_20_sq.npy", arr)
    with pytest.raises(SystemExit) as exc:
        run_r41.main(["--campaign", "a", "--targets", str(folder), "--out", str(tmp_path / "o"),
                      "--check-only", "--mc-dfm-root", ""])
    assert "d3 chol_060_nacl_10_bridge_20: md5" in str(exc.value)


def test_startup_checks_fail_when_the_box_leaves_the_limits(tmp_path, monkeypatch):
    cfg = copy.deepcopy(r41.CAMPAIGNS["b"]["param_cfg"])
    cfg["A"] = {"bounds": (0.5, 5.0), "init": 3.0}   # C_anchor 20 at 0 mM: U0 from 0.1
    monkeypatch.setitem(r41.CAMPAIGNS, "b", dict(r41.CAMPAIGNS["b"], param_cfg=cfg))
    with pytest.raises(SystemExit) as exc:
        run_r41.main(["--campaign", "b", "--smoke", "--out", str(tmp_path / "o"), "--check-only",
                      "--mc-dfm-root", ""])
    assert "d0 chol_020_nacl_00_bridge_20: only" in str(exc.value)


# ------------------------------------------------------------------ objective, both paths

@pytest.fixture
def stub_forward(monkeypatch):
    monkeypatch.setattr(run_r41, "box_fraction", lambda cfg, t, n=0: 1.0)

    def fake_sim(density, U_0, r0, n, m, outdir, **kw):
        return {"gsd_path": str(Path(outdir) / "DNA_assembly_fake.gsd"), "rmax": 3.0 * r0,
                "t_tol": 0.03, "n_pairs_below_rmin": 0}

    def fake_saxs(save_dir, **kw):
        d = Path(save_dir) / "S(q)_data"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "average_structure_factor.npy", crystal_curve(q1=0.0131, amp=6.0))

    monkeypatch.setattr(bo, "run_simulation", fake_sim)
    monkeypatch.setattr(bo, "convert_to_SAXS_fft", fake_saxs)


@pytest.mark.parametrize("campaign", ["a", "b"])
def test_sequential_smoke(campaign, tmp_path, stub_forward, fake_botorch):  # noqa: F811
    out = tmp_path / "out"
    run_r41.main(["--campaign", campaign, "--out", str(out), "--smoke", "--sequential",
                  "--mc-dfm-root", ""])
    blocks = [l for l in (out / "bo_trajectory.csv").read_text().splitlines()
              if l.startswith("# Iteration")]
    assert len(blocks) == 2 and all(",total_loss," in l for l in blocks)
    for eval_id in (0, 1):
        for ds in r41.CAMPAIGNS[campaign]["smoke_ids"]:
            diag = json.loads((out / f"eval_{eval_id:03d}" / ds / "shift_rmse_diagnostics.json")
                              .read_text())
            assert diag["params"]["peak_prominence"] == 0.45
            assert diag["params"]["dispersed_shift"] == 0.5
            assert diag["intensity_scale"] == "none" and diag["anchor_scale"] == 1.0
            assert diag["q_range"] == [0.0, 0.1]


@pytest.mark.parametrize("campaign", ["a", "b"])
def test_parallel_job_specs_carry_the_settings(campaign, tmp_path, stub_forward,
                                               fake_botorch, monkeypatch):  # noqa: F811
    import parallel
    specs, cfgs = [], []

    def submit(job_specs, cfg, **kw):
        cfgs.append(cfg)
        jobs = []
        for s in job_specs:
            specs.append(s)
            sim_dir = Path(s["worker_config"]["outdir"])
            (sim_dir / "DONE").write_text(json.dumps({
                "loss": 0.5, "result": {"rmax": 5.0, "t_tol": 0.03, "n_pairs_below_rmin": 0}}))
            jobs.append(sp.Job(idx=0, name=s["name"], ds_id=s["ds_id"], sim_dir=sim_dir,
                               config_path=sim_dir / "c.json", sbatch_path=sim_dir / "s.sbatch",
                               out_path=sim_dir / "o.out", done_status="DONE"))
        return jobs

    monkeypatch.setattr(parallel, "submit_jobs_with_retry", submit)
    monkeypatch.delenv("R41_GPU_PARTITION", raising=False)
    out = tmp_path / "out"
    run_r41.main(["--campaign", campaign, "--out", str(out), "--smoke", "--mc-dfm-root", ""])
    ids = sorted(int(i[1:]) for i in r41.CAMPAIGNS[campaign]["smoke_ids"])
    assert sorted(s["name"] for s in specs) == sorted(
        f"i{e:02d}_d{i:02d}" for e in (0, 1) for i in ids)
    by_id = {t["id"]: t for t in r41.targets(campaign)}
    for s in specs:
        loss = s["worker_config"]["loss"]
        assert (loss["datatype"], loss["trim_tail"]) == ("sq", 0)
        assert loss["metric"] == "shift_rmse" and loss["compare_q_range"] == [0.0, 0.1]
        assert loss["metric_kwargs"] == r41.METRIC_KWARGS
        assert Path(loss["exp_path"]) == r41.TARGET_DIR / by_id[s["ds_id"]]["file"]
        assert s["worker_config"]["run_kwargs"]["N"] == 5000
    c = r41.CAMPAIGNS[campaign]
    assert cfgs and all(cf.partition == c["partition"] and cf.time == c["job_time"]
                        and cf.max_wait == c["max_wait_h"] * 3600 for cf in cfgs)
