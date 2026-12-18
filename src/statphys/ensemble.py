"""Canonical thermodynamics of discrete spectra."""
from dataclasses import dataclass

import numpy as np


def _thermal_energy(temperature, k_b):
    t, k = float(temperature), float(k_b)
    if not (t > 0 and k > 0 and 0 < t * k < np.inf):
        raise ValueError("temperature and k_b must give a finite positive thermal energy")
    return t * k


@dataclass(frozen=True)
class Canonical:
    """Probabilities refer to levels, including their degeneracies."""

    probabilities: np.ndarray
    log_z: float
    internal_energy: float
    free_energy: float
    entropy: float
    heat_capacity: float

    def mean(self, values):
        """Average a finite observable specified once per level."""
        a = np.asarray(values, dtype=float)
        if a.shape != self.probabilities.shape or not np.isfinite(a).all():
            raise ValueError("supply one finite value per level")
        return float(self.probabilities @ a)


def canonical(energies, temperature, *, degeneracies=None, k_b=1.0):
    """Compute equilibrium quantities for a fixed spectrum at positive T."""
    kt = _thermal_energy(temperature, k_b)
    e = np.asarray(energies, dtype=float)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all():
        raise ValueError("energies must be a nonempty finite vector")
    g = np.ones_like(e) if degeneracies is None else np.asarray(degeneracies, dtype=float)
    if (g.shape != e.shape or not np.isfinite(g).all()
            or (g < 1).any() or (g != np.floor(g)).any()):
        raise ValueError("supply one positive integer degeneracy per level")

    # Remove the energy offset before exponentiating or computing fluctuations.
    ground = float(e.min())
    with np.errstate(over="ignore"):
        gap = e - ground
        x = gap / kt
        # Opposite-sign energies may overflow before division.
        large = np.isinf(gap)
        x[large] = e[large] / kt - ground / kt
    log_g = np.log(g)
    log_w = log_g - x
    shift = log_w.max()
    weights = np.exp(log_w - shift)
    norm = weights.sum()
    p = weights / norm
    log_rel = float(shift + np.log(norm))
    active = p > 0
    q, y = p[active], x[active]
    variance = q @ ((y - q @ y) ** 2)
    entropy = q @ (log_g[active] - np.log(q))
    p.setflags(write=False)
    return Canonical(
        probabilities=p,
        log_z=log_rel - ground / kt,
        internal_energy=float(p @ e),
        free_energy=ground - kt * log_rel,
        entropy=float(k_b) * float(entropy),
        heat_capacity=float(k_b) * float(variance),
    )
