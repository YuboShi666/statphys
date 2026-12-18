"""Nearest-neighbour square Ising model with periodic boundaries."""
from dataclasses import dataclass
from math import exp, isfinite
from operator import index

import numpy as np

from .backends.cpp import kernels
from .ensemble import _thermal_energy
from .random import native_seed


def _spins(spins):
    s = np.asarray(spins)
    if s.ndim != 2 or min(s.shape) < 2 or not np.isin(s, [-1, 1]).all():
        raise ValueError("expected a rectangular ±1 lattice with both dimensions >= 2")
    return s.astype(np.int8, copy=True)


def ising_energy(spins, *, coupling=1.0, field=0.0):
    """Total energy. Count the right and down bonds from each site."""
    s = _spins(spins)
    if not (isfinite(coupling) and isfinite(field)):
        raise ValueError("coupling and field must be finite")
    return _energy(s, coupling, field)


def _energy(s, coupling, field):
    bonds = sum(int((s * np.roll(s, 1, axis)).sum()) for axis in (0, 1))
    return -float(coupling) * bonds - float(field) * int(s.sum())


@dataclass(frozen=True)
class IsingRun:
    """Total energy and signed total magnetization after each retained sweep."""

    energy: np.ndarray
    magnetization: np.ndarray
    final_spins: np.ndarray
    heat_capacity_per_spin: float
    susceptibility_per_spin: float


def sample_ising(spins, temperature, *, samples=1000, burn_in=200,
                 interval=1, coupling=1.0, field=0.0, k_b=1.0, seed=None, algorithm="metropolis"):
    """One update is N local trials, one Wolff cluster, or one full cluster sweep."""
    kt = _thermal_energy(temperature, k_b)
    samples, burn_in, interval = map(index, (samples, burn_in, interval))
    if samples < 2 or burn_in < 0 or interval < 1:
        raise ValueError("require samples >= 2, burn_in >= 0 and interval >= 1")
    s = _spins(spins)
    j, h = float(coupling), float(field)
    if not (isfinite(j) and isfinite(h)):
        raise ValueError("coupling and field must be finite")

    s = np.ascontiguousarray(s)
    rng = np.random.default_rng(seed)
    if algorithm == "wolff":
        if j <= 0 or h != 0:
            raise ValueError("Wolff requires ferromagnetic coupling and zero field")
        child = native_seed(rng)
        bonds, magnetization, s = kernels().wolff(
            s, -np.expm1(-2*j/kt), samples, burn_in, interval, child)
        energy = -j*bonds
    elif algorithm in ("glauber", "kawasaki", "swendsen_wang"):
        code = ("glauber", "kawasaki", "swendsen_wang").index(algorithm)
        child = native_seed(rng)
        energies, magnets, states, _, _ = kernels().spin_run(
            s, np.array([1/kt]), j, h, samples, burn_in, interval, code, child)
        energy, magnetization, s = energies[0], magnets[0], states[0]
    elif algorithm == "metropolis":
        energy, magnetization = _metropolis(s, j, h, kt, samples, burn_in, interval, rng)
    else:
        raise ValueError("unknown Ising algorithm")
    return IsingRun(
        energy, magnetization, s,
        float(np.var(energy / kt) * float(k_b) / s.size),
        float(np.var(magnetization) / kt / s.size),
    )


def _metropolis(s, j, h, kt, samples, burn_in, interval, rng):
    bonds = sum(int((s * np.roll(s, 1, axis)).sum()) for axis in (0, 1))
    mag = int(s.sum())
    energy = np.empty(samples)
    magnetization = np.empty(samples, dtype=np.int64)
    # Include a null proposal to avoid a parity cycle at J = h = 0.
    accept = np.empty((2, 5))
    for spin in (-1, 1):
        for neighbors in range(-4, 5, 2):
            delta = 2 * spin * (j * neighbors + h)
            accept[(spin+1)//2, (neighbors+4)//2] = 0.5 * exp(-max(delta, 0) / kt)

    for sweep in range(1, burn_in + samples * interval + 1):
        sites = rng.integers(s.size, size=s.size)
        db, dm = kernels().sweep(s, sites, rng.random(s.size), accept)
        bonds += db
        mag += dm
        elapsed = sweep - burn_in
        if elapsed > 0 and elapsed % interval == 0:
            i = elapsed // interval - 1
            energy[i] = -j*bonds - h*mag
            magnetization[i] = mag

    return energy, magnetization


def block_sem(values, block_size):
    """Estimate standard error using equal, non-overlapping block means."""
    a = np.asarray(values, dtype=float)
    n = index(block_size)
    if a.ndim != 1 or not np.isfinite(a).all() or n < 1 or a.size < 2*n or a.size % n:
        raise ValueError("need at least two complete equal blocks of finite values")
    means = a.reshape(-1, n).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(means.size))
