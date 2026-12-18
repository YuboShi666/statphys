"""Self-exciting events, semi-Markov clocks and piecewise constant driving."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..backends.cpp import kernels
from ..core import integer, positive, real_array
from ..kinetics import rate_matrix
from ..monte_carlo import JumpPath, gillespie
from ..random import native_seed
from .ensemble import _initial


@dataclass(frozen=True)
class HawkesPath:
    """Marked event times and the predictable intensity of each observed mark."""

    t: np.ndarray
    marks: np.ndarray
    pre_intensity: np.ndarray
    rescaled_waits: np.ndarray
    tail: float
    end: float
    channels: int

    def counts(self):
        return np.bincount(self.marks, minlength=self.channels)

    @property
    def compensator(self):
        """Total integrated intensity through the final censored interval."""
        return float(self.rescaled_waits.sum()+self.tail)

    @property
    def log_likelihood(self):
        """Marked point process log likelihood conditional on initial excitation."""
        return float(np.log(self.pre_intensity).sum()-self.compensator)


def _hawkes(baseline, branching, decay, initial_excess):
    mu = np.atleast_1d(real_array(baseline, "baseline"))
    a = np.atleast_2d(real_array(branching, "branching"))
    if mu.ndim != 1 or not len(mu) or a.shape != (len(mu), len(mu)):
        raise ValueError("expected a baseline vector and matching square branching matrix")
    z = np.broadcast_to(real_array(initial_excess, "initial_excess"), mu.shape)
    if (mu < 0).any() or (z < 0).any() or (a < 0).any():
        raise ValueError("expected nonnegative intensities and excitation")
    return mu, a, positive(decay, "decay"), z


def hawkes(t_end, *, baseline, branching, decay, initial_excess=0., seed=None,
           max_events=10_000_000):
    """Exponential Hawkes process with a common decay and deterministic start.

    A mark j adds decay * branching[i,j] to the intensity of channel i.
    Scalars specify a univariate process. Stationarity requires spectral
    radius below one. Finite experiments can also use unstable parameters.
    """

    mu, a, beta, z = _hawkes(baseline, branching, decay, initial_excess)
    end = positive(t_end, "t_end")
    values = kernels().hawkes(mu, a, z, beta, end, integer(max_events, "max_events"),
                             native_seed(seed))
    return HawkesPath(*values, end, len(mu))


def hawkes_mean(t_end, *, baseline, branching, decay, initial_excess=0.):
    """Finite-time expected counts for the same initial condition as hawkes()."""
    mu, a, beta, z = _hawkes(baseline, branching, decay, initial_excess)
    n = len(mu)
    # d E[lambda]/dt = beta*((A-I) E[lambda] + mu), d E[N]/dt = E[lambda].
    block = np.zeros((2*n+1, 2*n+1))
    block[:n, :n] = beta*(a-np.eye(n))
    block[:n, -1] = beta*mu
    block[n:2*n, :n] = np.eye(n)
    state = np.r_[mu+z, np.zeros(n), 1.]
    result = (expm(positive(t_end, "t_end")*block) @ state)[n:2*n]
    if not np.isfinite(result).all():
        raise FloatingPointError("Hawkes mean exceeds double precision")
    return result


class SemiMarkovPath(JumpPath):
    """A fresh renewal starts at zero. Self-transitions count as renewals."""


def semi_markov(transition, initial, t_end, *, waiting, seed=None, max_events=1_000_000):
    """Choose j from row i and draw the positive hold waiting(rng, i, j).

    An all-zero row denotes absorption. The final incomplete hold contributes
    to occupancy and is excluded from the transition counts.
    """
    a = real_array(transition, "transition")
    if a.ndim != 2 or not a.size or len(a) != a.shape[1] or (a < 0).any():
        raise ValueError("expected a square nonnegative transition matrix")
    cdf = np.cumsum(a, axis=1)
    active = cdf[:, -1] > 0
    if not np.allclose(cdf[active, -1], 1., rtol=0, atol=1.e-12):
        raise ValueError("every nonzero row must sum to one")
    cdf[active] /= cdf[active, -1:]
    end, cap = positive(t_end, "t_end"), integer(max_events, "max_events")
    rng = np.random.default_rng(seed)
    i = int(_initial(initial, len(a), 1, rng)[0])
    times, states = [0.], [i]
    while active[i] and times[-1] < end:
        j = int(np.searchsorted(cdf[i], rng.random(), side="right"))
        t = times[-1]+positive(waiting(rng, i, j), "waiting time")
        if t > end:
            break
        if t <= times[-1]:
            raise FloatingPointError("waiting time below clock resolution")
        if len(times) > cap:
            raise RuntimeError("max_events exceeded, path not returned")
        i = j
        times.append(t)
        states.append(i)
    return SemiMarkovPath(np.array(times), np.array(states, dtype=np.int64), end, len(a))


@dataclass(frozen=True)
class ProtocolPath(JumpPath):
    """Physical jumps only, with a separate array of rate switch times."""

    rates: np.ndarray
    switches: np.ndarray
    stages: np.ndarray


def protocol_gillespie(rates, durations, initial, *, seed=None, max_events=10_000_000):
    """Exact finite-state trajectory for a prescribed piecewise constant protocol."""
    r, widths = real_array(rates, "rates"), real_array(durations, "durations")
    if (r.ndim != 3 or not r.size or widths.shape != (len(r),) or (widths <= 0).any()):
        raise ValueError("supply one positive duration per rate matrix")
    for matrix in r:
        rate_matrix(matrix)
    boundaries = np.r_[0., np.cumsum(widths)]
    if not np.isfinite(boundaries[-1]) or np.any(np.diff(boundaries) <= 0):
        raise ValueError("protocol durations exceed clock resolution")
    cap, rng = integer(max_events, "max_events"), np.random.default_rng(seed)
    state = int(_initial(initial, r.shape[1], 1, rng)[0])
    times, states, stages = [[0.]], [[state]], []
    for k, (matrix, duration) in enumerate(zip(r, widths)):
        # The residual exponential clock can be restarted at a rate switch.
        part = gillespie(matrix, state, duration, seed=rng, max_events=max(cap, 1))
        count = len(part.states)-1
        cap -= count
        if cap < 0:
            raise RuntimeError("max_events exceeded by protocol")
        times.append(boundaries[k]+part.t[1:])
        states.append(part.states[1:])
        stages.append(np.full(count, k, dtype=np.int64))
        state = int(part.states[-1])
    t = np.concatenate(times)
    if np.any(np.diff(t) <= 0) or t[-1] > boundaries[-1]:
        raise FloatingPointError("event times exceed protocol clock resolution")
    return ProtocolPath(t, np.concatenate(states).astype(np.int64), boundaries[-1], r.shape[1],
                        r.copy(), boundaries[1:-1], np.concatenate(stages))
