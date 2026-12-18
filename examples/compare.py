"""Compare all 16 states of a periodic 2×2 lattice against Monte Carlo."""
from itertools import product

import numpy as np

from statphys import block_sem, canonical, ising_energy, sample_ising

states = np.array(list(product([-1, 1], repeat=4))).reshape(-1, 2, 2)
energies = [ising_energy(s) for s in states]
print("T     exact U/N    sampled U/N    block SEM")
for t in (2.0, 3.0, 5.0):
    exact = canonical(energies, t)
    run = sample_ising(states[0], t, samples=10000, burn_in=500, seed=int(t))
    u = run.energy / 4
    print(f"{t:.1f}   {exact.internal_energy/4:10.5f}   {u.mean():12.5f}   {block_sem(u, 200):10.5f}")
