"""Discrete equilibrium ensembles and ideal-gas occupations."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.special import expit

from .ensemble import canonical, _thermal_energy


@dataclass(frozen=True)
class Microcanonical:
    probabilities: np.ndarray
    multiplicity: int
    entropy: float
    internal_energy: float


@dataclass(frozen=True)
class GrandCanonical:
    probabilities: np.ndarray
    log_xi: float
    grand_potential: float
    internal_energy: float
    mean_particles: float
    particle_variance: float
    entropy: float


def microcanonical(energies, energy, *, width=0., degeneracies=None, k_b=1.):
    """Use the closed energy shell [energy-width/2, energy+width/2]."""
    e = np.asarray(energies, float)
    g = np.ones_like(e) if degeneracies is None else np.asarray(degeneracies, float)
    if (e.ndim != 1 or not np.isfinite(e).all() or g.shape != e.shape
            or not np.isfinite(g).all() or (g < 1).any() or (g != np.floor(g)).any()):
        raise ValueError("expected a finite spectrum with positive integer multiplicities")
    if not all(map(isfinite, (energy, width, k_b))) or width < 0 or k_b <= 0:
        raise ValueError("invalid shell or k_b")
    weights = np.where(abs(e-energy) <= width/2, g, 0.)
    count = sum(map(int, weights))
    if not count:
        raise ValueError("empty energy shell")
    p = weights / float(count)
    return Microcanonical(p, count, float(k_b*np.log(float(count))), float(p @ e))


def grand_canonical(energies, particles, temperature, mu, *, degeneracies=None, k_b=1.):
    """Enumerate many-body levels with fluctuating particle number."""
    e, n = np.asarray(energies, float), np.asarray(particles, float)
    if (not isfinite(mu) or n.shape != e.shape or not np.isfinite(n).all()
            or (n < 0).any() or (n != np.floor(n)).any()):
        raise ValueError("expected finite mu and one nonnegative integer count per level")
    result = canonical(e - mu*n, temperature, degeneracies=degeneracies, k_b=k_b)
    avg = result.mean(n)
    return GrandCanonical(result.probabilities, result.log_z, result.free_energy,
                          result.mean(e), avg, result.mean((n-avg)**2), result.entropy)


def _argument(energies, temperature, mu, k_b):
    e = np.asarray(energies, float)
    if not np.isfinite(e).all() or not isfinite(mu):
        raise ValueError("energies and chemical potential must be finite")
    with np.errstate(over="ignore"):
        return (e-mu) / _thermal_energy(temperature, k_b)


def fermi_dirac(energies, temperature, mu=0., *, k_b=1.):
    """Mean occupation per fermionic single-particle state."""
    return expit(-_argument(energies, temperature, mu, k_b))


def bose_einstein(energies, temperature, mu=0., *, k_b=1.):
    """Finite bosonic occupations, excluding a condensate."""
    x = _argument(energies, temperature, mu, k_b)
    if np.any(x <= 0):
        raise ValueError("mu must lie below every supplied energy")
    with np.errstate(over="ignore"):
        return 1. / np.expm1(x)


def maxwell_boltzmann(energies, temperature, mu=0., *, k_b=1.):
    """Classical dilute limit of the single-state occupation."""
    return np.exp(-_argument(energies, temperature, mu, k_b))
