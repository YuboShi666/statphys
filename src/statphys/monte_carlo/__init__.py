"""Exact finite-state jump paths and their residence statistics."""
from dataclasses import dataclass

import numpy as np

from ..backends.cpp import kernels
from ..core import integer, positive, real_array
from ..kinetics import _probability, rate_matrix
from ..random import native_seed


@dataclass(frozen=True)
class JumpPath:
    """Right-continuous path. The first row is the initial state at t=0."""

    t: np.ndarray
    states: np.ndarray
    end: float
    n_states: int

    def at(self, times):
        """Observe the state including any jump exactly at the requested time."""
        times = np.asarray(times, float)
        if np.any((times < 0) | (times > self.end)) or not np.isfinite(times).all():
            raise ValueError("observation outside the simulated interval")
        return self.states[np.searchsorted(self.t, times, side="right")-1]

    def occupation(self):
        """Fraction of the horizon spent in each state, including the final dwell."""
        return np.bincount(self.states, weights=np.diff(self.t, append=self.end),
                           minlength=self.n_states)/self.end

    def counts(self):
        """Directed jump counts, indexed by source and destination."""
        pairs = self.states[:-1]*self.n_states + self.states[1:]
        return np.bincount(pairs, minlength=self.n_states**2).reshape(
            self.n_states, self.n_states)


def gillespie(rates, initial, t_end, *, seed=None, max_events=10_000_000):
    """Direct SSA on constant finite-state rates. Initial is an index or a law."""
    r = real_array(rates, "rates")
    n = len(rate_matrix(r))
    end = positive(t_end, "t_end")
    cap = integer(max_events, "max_events")
    rng = np.random.default_rng(seed)
    if np.ndim(initial) == 0:
        start = integer(initial, "initial", minimum=0)
        if start >= n:
            raise ValueError("initial state out of range")
    else:
        start = rng.choice(n, p=_probability(initial, n))
    child = native_seed(rng)
    t, x = kernels().jumps(r, start, end, cap, child)
    return JumpPath(t, x, end, n)


from .spin import (
    cone_acceptance, cone_delta_energy, cone_monte_carlo, constrained_glauber,
    parallel_tempering, wang_landau,
)
from .general import MCMCRun, metropolis_hastings

__all__ = [
    "JumpPath", "gillespie", "parallel_tempering", "wang_landau", "cone_monte_carlo",
    "cone_acceptance", "cone_delta_energy", "constrained_glauber", "MCMCRun", "metropolis_hastings",
]
