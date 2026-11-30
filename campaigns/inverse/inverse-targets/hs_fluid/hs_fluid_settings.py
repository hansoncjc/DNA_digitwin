"""
Settings of the hard-sphere fluid target (HS_fluid.py, run_fluid_target.py) as
pure functions of the packing fraction phi and the contact diameter sigma_HS.

Rule (author, 2026-11-29, TIMELINE 4.4): a fluid of contact diameter sigma_HS
is the sigma_HS = 1 fluid with every length times sigma_HS and every time,
including the time step, times sigma_HS**2. With gamma = kT = 1 the free
diffusion coefficient is 1 for any sigma_HS, so a structural relaxation time
scales as sigma_HS**2; the Heyes-Melrose softness sqrt(pi dt)/sigma_HS and
the step size sqrt(dt)/sigma_HS stay the same when dt scales as sigma_HS**2.
So phi_eff and every step count are those of sigma_HS = 1, and sigma_HS = 1
gives the constants of the original scripts (from klone, 2026-09-16).

Lengths: lattice cell, potential range (table rmax), neighbour-list buffer
(HOOMD v2 default 0.4), particle diameter. Times: dt, t_rand, t_eq, t_samp
(the frame spacing follows). Unchanged: N, N_image, table width, gamma, kT,
and in stage 2 N_drop, N_frames, L_box = 100 sigma, N_grid = 600.

    python hs_fluid_settings.py traj PHI [SIGMA_HS]   print the stage-1 GSD name
"""
import math
import sys

# Stage 1 (HS_fluid.py), sigma_HS = 1 values
N = 17576                 # 26^3 particles on a simple cubic lattice
N_UNIT = 26
DT = 1e-4                 # sets phi_eff through d_eff = sigma_HS - sqrt(pi dt)
T_RAND = 10.0
T_EQ = 300.0
T_SAMP = 850.0
N_IMAGE = 16
R_BUFF = 0.4              # HOOMD v2 md.nlist.cell default
TABLE_WIDTH = 1000

# Stage 2 (run_fluid_target.py)
D_CORE = 24.6             # nm, silica core = sigma; saxsfft q conversion
RHO_DEFAULT = 0.30        # rho* inside the droplet when --phi is not given
N_DROP = 5000
N_FRAMES = 16
L_BOX = 100.0
N_GRID = 600


def _check(phi, sigma_hs):
    if phi is not None and not 0.0 < phi < 1.0:
        raise ValueError(f"phi must be in (0, 1): {phi}")
    if not sigma_hs > 0.0:
        raise ValueError(f"sigma_HS must be positive: {sigma_hs}")


def stage1(phi, sigma_hs=1.0):
    """HS_fluid.py settings for packing fraction ``phi`` and contact diameter ``sigma_hs``."""
    _check(phi, sigma_hs)
    s, s2 = float(sigma_hs), float(sigma_hs) ** 2
    dt = DT * s2
    t_rand, t_eq, t_samp = T_RAND * s2, T_EQ * s2, T_SAMP * s2
    n_samp = int(round(t_samp / dt))
    prefix = "HS_N{}_phi{:.4f}".format(N, phi)
    if s != 1.0:
        prefix += "_sHS{:.3f}".format(s)
    return {
        "N": N, "N_unit": N_UNIT, "sigma_hs": s,
        "L_unit": s * (math.pi / (6.0 * phi)) ** (1.0 / 3.0),
        "dt": dt, "t_rand": t_rand, "t_eq": t_eq, "t_samp": t_samp, "N_image": N_IMAGE,
        "N_rand": int(round(t_rand / dt)), "N_eq": int(round(t_eq / dt)), "N_samp": n_samp,
        "N_imageperiod": int(round(n_samp / N_IMAGE)),
        "r_buff": R_BUFF * s, "table_rmax": s, "table_width": TABLE_WIDTH,
        "fileprefix": prefix,
    }


def stage2(phi=None, sigma_hs=1.0):
    """run_fluid_target.py geometry: rho* = 6 phi / (pi sigma_HS^3), D from N_drop and rho*."""
    _check(phi, sigma_hs)
    s = float(sigma_hs)
    rho = RHO_DEFAULT if phi is None else 6.0 * phi / (math.pi * s ** 3)
    d = (6.0 * N_DROP / (math.pi * rho)) ** (1.0 / 3.0)
    pad = L_BOX / d
    return {
        "sigma_hs": s, "rho": rho, "D": d, "pad": pad, "phi": rho * (math.pi / 6.0) * s ** 3,
        "N_drop": N_DROP, "N_frames": N_FRAMES, "L_box": L_BOX, "N_grid": N_GRID,
        "subdir": ("hs", "rho{:g}".format(rho), "D{:.2f}".format(d), "pad{:.4g}".format(pad)),
    }


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "traj":
        sig = float(sys.argv[3]) if len(sys.argv) == 4 else 1.0
        print(stage1(float(sys.argv[2]), sig)["fileprefix"] + ".gsd")
    else:
        sys.exit(__doc__)
