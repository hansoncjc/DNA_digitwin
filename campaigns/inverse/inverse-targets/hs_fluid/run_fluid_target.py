import gsd.hoomd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from saxsfft import StructureFactor
import argparse

# Turn an HS_fluid.py trajectory into an inverse-design target: cut a sphere of
# diameter D out of each frame, drop the sphere into a 100-sigma box without
# running any further simulation, then average S(q). Positions are already in
# sigma units (SCALE = 1).

# Particle geometry. sigma = the silica core diameter, which is also the reduced
# length unit of the Lattice pipeline (saxsfft converts q with particle_diameter).
# No lipid shell. HS_fluid.py uses sigma units, so SCALE = 1 (was SIGMA_HS/2
# when the length unit was the radius). The contact diameter SIGMA_HS is 1 unless
# --sigma-hs is given (TIMELINE 4.4, 2026-11-29); every geometry setting comes
# from hs_fluid_settings.stage2, which gives the original values at sigma_HS = 1.
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hs_fluid_settings
SCALE = 1. # sigma per HS_fluid.py length unit

# Get the HS_fluid.py trajectory from the command line.
# Optional --phi: if given, rho* = 6*phi/(pi*sigma_HS^3) so D and pad follow the
# source packing. If omitted, RHO stays 0.30 (original D=31.69, pad=3.155).
# Optional --out-dir: where hs/rho.../D.../pad... is written (default: next to
# this script, as before).
parser = argparse.ArgumentParser()
parser.add_argument('traj')
parser.add_argument('--phi', type=float, default=None)
parser.add_argument('--sigma-hs', type=float, default=1.0)
parser.add_argument('--out-dir', default=None)
args = parser.parse_args()
G = hs_fluid_settings.stage2(args.phi, args.sigma_hs)

D_CORE = hs_fluid_settings.D_CORE # silica core diameter [nm] = sigma
SIGMA_HS = G['sigma_hs'] # contact diameter in sigma

# Target geometry
RHO = G['rho'] # N/V * sigma^3 inside the droplet
N_DROP = G['N_drop'] # particles kept in the sphere
N_FRAMES = G['N_frames'] # droplets averaged over
D = G['D'] # sphere diameter
L_BOX = G['L_box'] # padded box; matches the BO box at N = 5000, rho_box = 0.005
PAD = G['pad']

# S(q) extraction. N_GRID must match the BO side: the nearest-grid-point density
# assignment damps S(q) by prod sinc^2(q_i*L/(2*N_grid)), which the loss cannot absorb.
N_GRID = G['N_grid']
TRIM = slice(3, -3)

# Output directory, mirroring the lattice target layout
base = Path(__file__).resolve().parent if args.out_dir is None else Path(args.out_dir).resolve()
outdir = base.joinpath(*G['subdir'])
outdir.mkdir(parents=True, exist_ok=True)

# Cut one droplet per frame. The cut centre is randomized so the frames give
# genuinely different droplets, and the N_DROP nearest particles are kept so that
# every frame has the same N (the implied D then varies by ~0.1%).
rng = np.random.default_rng(0)
droplets = []
with gsd.hoomd.open(args.traj, 'r') as traj:
    for i in range(len(traj) - N_FRAMES, len(traj)):
        frame = traj[i]
        L = frame.configuration.box[0]*SCALE
        x = np.array(frame.particles.position)*SCALE
        if not D < L: # the cut would wrap through periodic images
            sys.exit('droplet D = {:.3f} does not fit the source box L = {:.3f}'.format(D, L))
        centre = rng.uniform(-L/2., L/2., 3)
        x = (x - centre + L/2.) % L - L/2. # minimum image about the cut centre
        r = np.linalg.norm(x, axis=1)
        droplets.append(x[np.argsort(r)[:N_DROP]])

# Write all droplets into one GSD with the padded box. Nothing wraps because the
# droplet radius D/2 is well inside L_BOX/2, so no PBC handling is needed.
gsd_path = outdir/'fluid_droplets.gsd'
with gsd.hoomd.open(str(gsd_path), 'w') as out:
    for x in droplets:
        frame = gsd.hoomd.Frame()
        frame.particles.N = N_DROP
        frame.particles.types = ['A']
        frame.particles.typeid = np.zeros(N_DROP, dtype=np.uint32)
        frame.particles.position = x.astype(np.float32)
        frame.particles.diameter = np.full(N_DROP, SIGMA_HS, dtype=np.float32)
        frame.configuration.box = [L_BOX, L_BOX, L_BOX, 0., 0., 0.]
        out.append(frame)

D_eff = 2.*np.mean([np.linalg.norm(x, axis=1).max() for x in droplets])
print('sigma_HS = {:.5f} sigma = {:.1f} nm'.format(SIGMA_HS, SIGMA_HS*D_CORE))
print('phi = {:.5f}, rho* = {:g}'.format(RHO*(np.pi/6.)*SIGMA_HS**3, RHO))
print('D = {:.4f} sigma (realized {:.4f}), L_box = {:g}, pad = {:.4f}'.format(D, D_eff, L_BOX, PAD))
print('wrote {} droplets of {} particles: {}'.format(len(droplets), N_DROP, gsd_path))

# S(q), averaged over all frames by saxsfft (it sums the shell counts frame by frame)
sf = StructureFactor(gsd_path=str(gsd_path), N_grid=N_GRID, frames='all',
                     particle_diameter=D_CORE, trim=TRIM)
q, sq = sf.compute_s_1d()

# saxsfft writes both formats automatically; give them target-specific names
(outdir/'average_structure_factor.npy').replace(outdir/'target_sq.npy')
(outdir/'average_structure_factor.txt').replace(outdir/'target_sq.txt')
print('wrote target_sq.npy / target_sq.txt ({} q-points, q in A^-1)'.format(len(q)))

# Plots: full range and the inverse-design comparison window
title = r'HS fluid target ($\rho^*={:g}$, $\phi={:.3f}$, $\sigma_{{HS}}={:.1f}$ nm, $D={:.1f}\sigma$, pad$={:.3f}$)'.format(
    RHO, RHO*(np.pi/6.)*SIGMA_HS**3, SIGMA_HS*D_CORE, D, PAD)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(q, sq, color='navy', linewidth=1.4)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel(r'$q$ ($\mathrm{\AA}^{-1}$)')
ax.set_ylabel(r'$S(q)$')
ax.set_title(title, fontsize=9)
fig.savefig(outdir/'structure_factor.png', dpi=300, bbox_inches='tight')
plt.close(fig)

m = (q >= 0.01) & (q <= 0.06)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(q[m], sq[m], color='navy', linewidth=1.4)
ax.axvspan(0.01, 0.04, color='orange', alpha=0.15)
ax.set_xlabel(r'$q$ ($\mathrm{\AA}^{-1}$)')
ax.set_ylabel(r'$S(q)$')
ax.set_title(title + '\n' + r'shaded: current 0.01--0.04 window', fontsize=9)
ax.grid(True, alpha=0.3)
fig.savefig(outdir/'structure_factor_zoom.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print('wrote structure_factor.png / structure_factor_zoom.png')
