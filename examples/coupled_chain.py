"""Benchmark one pinned chain and check the equal-time thermal correlations."""
import argparse
from time import perf_counter

import numpy as np
import statphys as sp


def simulate(sites, backend, seed):
    springs = sp.SpringNetwork.ring(coupling=1., pinning=1.)
    metrics = {
        "x2": lambda t, x, v: np.mean(x*x),
        "v2": lambda t, x, v: np.mean(v*v),
        "neighbor": lambda t, x, v: np.mean(x*np.roll(x, 1)),
    }
    return sp.coupled_langevin(
        springs, np.zeros(sites), dt=0.02, burn_in=500, steps=500,
        stride=50, seed=seed, backend=backend, observables=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=4096)
    parser.add_argument("--backend", choices=("cpu", "numpy"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    start = perf_counter()
    result = simulate(args.sites, args.backend, args.seed)
    print(f"{args.sites} sites on {result.backend} in {perf_counter()-start:.3f} s")
    print("Observable     Time mean    Large-ring equilibrium")
    theory = {"x2": 1/np.sqrt(5), "v2": 1., "neighbor": (3/np.sqrt(5)-1)/2}
    for key, target in theory.items():
        print(f"{key:12} {result.moments[key].mean:11.6f} {target:14.6f}")
