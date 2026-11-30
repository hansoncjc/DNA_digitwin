import hoomd
from hoomd import md
import numpy as np
from datetime import datetime
import argparse

# Hard-sphere fluid for the inverse-design target. Same potential and integrator
# as HOOMD/HS.py; only N and the sampling schedule differ. Runs on klone (HOOMD v2).
#
# Length unit here is sigma, the silica core diameter. No lipid shell. Pass phi
# on the command line, and optionally sigma_HS after it (contact diameter, default 1).
# Both are positional: hoomd.context.initialize() parses sys.argv with optparse
# and stops on any option it does not know (an option --sigma-hs failed on klone,
# 2026-11-29); positional arguments pass through it.
# Every setting comes from hs_fluid_settings.stage1: lengths scale with sigma_HS,
# times and dt with sigma_HS**2 (TIMELINE 4.4, 2026-11-29); sigma_HS = 1 gives
# the original constants (N 17576, dt 1e-4, t_rand 10, t_eq 300, t_samp 850,
# 16 images 53 tau apart).
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hs_fluid_settings

# Get the volume fraction (and the contact diameter) from the command line
parser = argparse.ArgumentParser()
parser.add_argument('phi', type=float)
parser.add_argument('sigma_hs', type=float, nargs='?', default=1.0)
args = parser.parse_args()
phi = args.phi
S = hs_fluid_settings.stage1(phi, args.sigma_hs)
sigma_hs = S['sigma_hs']

# System parameters
N = S['N'] # number of particles (26^3). L = 26*L_unit; must exceed D.
dt = S['dt'] # time step (d_eff = sigma_HS - sqrt(pi*dt): dt/sigma_HS^2 sets phi_eff)

# Construct the output file name
fileprefix = S['fileprefix']

# Numbers of time steps (the same for every sigma_HS)
N_rand = S['N_rand']
N_eq = S['N_eq']
N_samp = S['N_samp']
N_imageperiod = S['N_imageperiod']

# The Brownian seed is the wall-clock microsecond, as before; it is printed and saved.
seed = datetime.now().microsecond
print('sigma_HS = {:g}, phi = {:g}, dt = {:g}, t_rand/t_eq/t_samp = {:g}/{:g}/{:g}, '
      'steps {}/{}/{}, image period {}, seed {}'.format(
          sigma_hs, phi, dt, S['t_rand'], S['t_eq'], S['t_samp'],
          N_rand, N_eq, N_samp, N_imageperiod, seed), flush=True)
with open(fileprefix + '_seed.txt', 'w') as f:
    f.write('{}\n'.format(seed))

# Initialize particles on a simple cubic lattice
N_unit = S['N_unit'] # number of unit cells in each dimension
L_unit = S['L_unit'] # unit cell dimension (sigma_HS*(pi/(6 phi))^(1/3))
hoomd.context.initialize()
system = hoomd.init.create_lattice(unitcell=hoomd.lattice.sc(a=L_unit, type_name='A'), n=N_unit)

# Set particle diameter
for p in system.particles: p.diameter = sigma_hs

# Create neighbor list
nl = md.nlist.cell(r_buff=S['r_buff']) # 0.4 (the HOOMD v2 default) times sigma_HS

# Function for hard sphere potential
def hs_potential(r, rmin, rmax, dt, sigma):
    U = 1./(4.*dt)*(sigma - r)**2.
    F = 1./(2.*dt)*(sigma - r)
    return(U, F)

# Interpolation table for hard sphere repulsions
hs = hoomd.md.pair.table(width=S['table_width'], nlist=nl)
hs.pair_coeff.set('A', 'A', func=hs_potential, rmin=0., rmax=S['table_rmax'], coeff=dict(dt=dt, sigma=sigma_hs))

# Establish BD integrator. Overdamped is required: the per-step displacement
# F*dt/gamma = delta/2 is what removes an overlap of depth delta in one step.
all = hoomd.group.all()
md.integrate.mode_standard(dt=dt)
bd = md.integrate.brownian(group=all, kT=1, seed=seed)
bd.set_gamma('A', gamma=1.)

# Randomize as hard spheres
hoomd.run(N_rand)

# Equilibrate
hoomd.run(N_eq)

# Set up sampling
gsd_dump = hoomd.dump.gsd(filename=fileprefix+'.gsd', period=N_imageperiod, group=all, overwrite=True)

# Sample
hoomd.run(N_samp+1)
gsd_dump.disable()

# HOOMD omits default diameter=1 from GSD; write sigma_HS so OVITO uses radius sigma_HS/2.
import gsd.hoomd
gsd_path = fileprefix+'.gsd'
tmp_path = gsd_path+'.tmp'
with gsd.hoomd.open(gsd_path, 'r') as src, gsd.hoomd.open(tmp_path, 'w') as dst:
    for src_frame in src:
        frame = gsd.hoomd.Frame()
        frame.configuration.box = src_frame.configuration.box
        frame.configuration.step = src_frame.configuration.step
        n = int(src_frame.particles.N)
        frame.particles.N = n
        types = src_frame.particles.types
        frame.particles.types = list(types) if types else ['A']
        frame.particles.typeid = np.array(src_frame.particles.typeid, copy=True)
        frame.particles.position = np.array(src_frame.particles.position, copy=True)
        frame.particles.diameter = np.full(n, sigma_hs, dtype=np.float32)
        dst.append(frame)
os.replace(tmp_path, gsd_path)
