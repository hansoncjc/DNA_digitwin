"""HS fluid target settings (campaigns/inverse/inverse-targets/hs_fluid/hs_fluid_settings.py).

Rule (TIMELINE 4.4, 2026-11-29): lengths x sigma_HS, times and dt x sigma_HS**2.
sigma_HS = 1 must give the constants of the original klone scripts (2026-09-16),
which made the R6.6 target fluid_hs_rho0.763944_D23.21_pad4.309.
"""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HS_DIR = REPO / "campaigns" / "inverse" / "inverse-targets" / "hs_fluid"
_spec = importlib.util.spec_from_file_location("hs_fluid_settings", HS_DIR / "hs_fluid_settings.py")
hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hs)

# The original HS_fluid.py (klone copy, md5 86600955ad4f06d7978730d7cd21601a), phi = 0.4
ORIGINAL_STAGE1 = {
    "N": 17576, "N_unit": 26, "dt": 1e-4, "t_rand": 10, "t_eq": 300, "t_samp": 850, "N_image": 16,
    "N_rand": 100000, "N_eq": 3000000, "N_samp": 8500000, "N_imageperiod": 531250,
    "r_buff": 0.4, "table_rmax": 1.0, "table_width": 1000, "fileprefix": "HS_N17576_phi0.4000",
}
LENGTHS = ("L_unit", "r_buff", "table_rmax", "sigma_hs")
TIMES = ("dt", "t_rand", "t_eq", "t_samp")
STEPS = ("N_rand", "N_eq", "N_samp", "N_imageperiod")


def test_sigma1_is_the_original_stage1():
    s = hs.stage1(0.4)
    for k, v in ORIGINAL_STAGE1.items():
        assert s[k] == v, k
    assert s["L_unit"] == (math.pi / (6.0 * 0.4)) ** (1.0 / 3.0)    # original expression, bitwise
    assert hs.stage1(0.4, 1.0) == s
    # the step count of the original job log (job 40218830): 100000 + 3100000 + 8500001
    assert s["N_rand"] + s["N_eq"] + s["N_samp"] + 1 == 11600001


@pytest.mark.parametrize("phi", [0.157, 0.3, 0.4])
def test_sigma2_scales_lengths_by_s_and_times_by_s2(phi):
    a, b = hs.stage1(phi), hs.stage1(phi, 2.0)
    for k in LENGTHS:
        assert b[k] == pytest.approx(2.0 * a[k], rel=1e-15), k
    for k in TIMES:
        assert b[k] == pytest.approx(4.0 * a[k], rel=1e-15), k
    for k in STEPS + ("N", "N_unit", "N_image", "table_width"):
        assert b[k] == a[k], k
    # same packing fraction and same Heyes-Melrose softness sqrt(pi dt)/sigma_HS
    phi_b = (math.pi / 6.0) * b["sigma_hs"] ** 3 / b["L_unit"] ** 3
    assert phi_b == pytest.approx(phi, rel=1e-14)
    assert math.sqrt(math.pi * b["dt"]) / b["sigma_hs"] == pytest.approx(
        math.sqrt(math.pi * a["dt"]) / a["sigma_hs"], rel=1e-14)
    assert b["fileprefix"] == a["fileprefix"] + "_sHS2.000"


def test_sigma1_is_the_original_stage2():
    # without --phi: RHO 0.30 (D 31.69, pad 3.155); with --phi 0.4: the R6.6 target directory
    g = hs.stage2()
    assert g["rho"] == 0.30 and g["D"] == (6. * 5000 / (math.pi * 0.30)) ** (1. / 3.)
    assert g["subdir"] == ("hs", "rho0.3", "D31.69", "pad3.155")
    g = hs.stage2(0.4)
    assert g["rho"] == 6. * 0.4 / math.pi
    assert g["subdir"] == ("hs", "rho0.763944", "D23.21", "pad4.309")
    assert (g["N_drop"], g["N_frames"], g["L_box"], g["N_grid"], g["sigma_hs"]) == (5000, 16, 100.0, 600, 1.0)


def test_sigma2_stage2_is_the_r71g_target_directory():
    g, g1 = hs.stage2(0.4, 2.0), hs.stage2(0.4)
    assert g["subdir"] == ("hs", "rho0.095493", "D46.42", "pad2.154")
    assert g["phi"] == pytest.approx(0.4, rel=1e-14)
    assert g["D"] == pytest.approx(2.0 * g1["D"], rel=1e-14)
    assert g["rho"] == pytest.approx(g1["rho"] / 8.0, rel=1e-14)
    assert (g["L_box"], g["N_grid"], g["N_drop"]) == (100.0, 600, 5000)    # the BO box and grid stay
    # the inverse-targets name used by the R7.1g-i configs
    assert "fluid_hs_" + "_".join(g["subdir"][1:]) == "fluid_hs_rho0.095493_D46.42_pad2.154"


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_droplet_fits_the_source_box(sigma):
    a, g = hs.stage1(0.4, sigma), hs.stage2(0.4, sigma)
    assert g["D"] < a["N_unit"] * a["L_unit"]          # the cut does not wrap (28.44 / 56.89 sigma)
    assert g["D"] < g["L_box"]


@pytest.mark.parametrize("phi,sigma", [(0.0, 1.0), (1.0, 1.0), (0.4, 0.0), (0.4, -2.0)])
def test_bad_inputs_are_refused(phi, sigma):
    with pytest.raises(ValueError):
        hs.stage1(phi, sigma)


def test_traj_name_cli_matches_the_job_script():
    run = lambda *a: subprocess.run([sys.executable, str(HS_DIR / "hs_fluid_settings.py"), "traj", *a],
                                    capture_output=True, text=True, check=True).stdout.strip()
    assert run("0.400") == run("0.400", "1") == "HS_N17576_phi0.4000.gsd"    # printf '%.4f' as before
    assert run("0.400", "2") == "HS_N17576_phi0.4000_sHS2.000.gsd"


def test_hs_fluid_py_takes_only_positional_arguments():
    # hoomd.context.initialize() parses sys.argv with optparse and exits on any option it
    # does not know ("no such option: --sigma-hs", klone 2026-11-29), so the HOOMD script
    # takes phi and sigma_HS positionally; the job script passes them that way.
    import ast
    tree = ast.parse((HS_DIR / "HS_fluid.py").read_text())
    names = [n.args[0].value for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
    assert names == ["phi", "sigma_hs"]
    sh = (HS_DIR / "run_hs_fluid_target.sh").read_text()
    assert 'HS_fluid.py" "${PHI}" "${SIGMA_HS}"' in sh and "HS_fluid.py\" \"${PHI}\" --" not in sh
