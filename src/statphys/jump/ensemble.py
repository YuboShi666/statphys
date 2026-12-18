"""Independent finite-state continuous-time paths with online additive statistics."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..backends.cpp import kernels
from ..core import integer, positive, real_array
from ..kinetics import _observables, _probability, rate_matrix
from ..random import native_seed


@dataclass(frozen=True)
class JumpEnsemble:
    """One row per path. Dwell and observable are totals over the full horizon."""

    initial: np.ndarray
    final: np.ndarray
    events: np.ndarray
    dwell: np.ndarray
    observable: np.ndarray
    log_weight: np.ndarray
    end: float

    @property
    def occupation(self):
        return self.dwell/self.end

    @property
    def current(self):
        return self.observable/self.end


def _initial(initial, n, paths, rng):
    if np.ndim(initial) == 0:
        start = integer(initial, "initial", 0)
        if start >= n:
            raise ValueError("initial state out of range")
        return np.full(paths, start, dtype=np.int64)
    return rng.choice(n, p=_probability(initial, n), size=paths)


def gillespie_ensemble(rates, initial, t_end, *, paths, increments=None, state_values=None,
                       proposal=None, seed=None, workers=1, max_events=10_000_000):
    """Simulate independent finite chains without recording event histories.

    The additive observable sums edge increments and integrates state_values.
    A proposal matrix with identical directed support changes the simulation
    rates. log_weight is log(target path law / proposal path law), including
    the last holding interval. Both processes use the same initial law.
    """

    r = real_array(rates, "rates")
    n = len(rate_matrix(r))
    g, v = _observables(n, increments, state_values)
    p, cap = integer(paths, "paths"), integer(max_events, "max_events")
    end, workers = positive(t_end, "t_end"), integer(workers, "workers")
    if workers > 256:
        raise ValueError("use at most 256 workers")
    sim = r if proposal is None else real_array(proposal, "proposal")
    if proposal is not None and (len(rate_matrix(sim)) != n or
                                 not np.array_equal(sim > 0, r > 0)):
        raise ValueError("proposal and target require identical directed support")
    ratio = np.zeros_like(r)
    if proposal is not None:
        edges = r > 0
        ratio[edges] = np.log(r[edges])-np.log(sim[edges])
    rng = np.random.default_rng(seed)
    key = native_seed(rng)
    starts = _initial(initial, n, p, rng)
    parts = min(workers, p)

    def run(i):
        start, stop = i*p//parts, (i+1)*p//parts
        return kernels().jump_batch(sim, starts[start:stop], g, ratio, end, cap, key, start)

    if parts == 1:
        final, events, dwell, total, logw = run(0)
    else:
        with ThreadPoolExecutor(max_workers=parts) as pool:
            blocks = list(pool.map(run, range(parts)))
        final, events, dwell, total, logw = (np.concatenate(group) for group in zip(*blocks))
    if state_values is not None:
        total += dwell @ v
    if proposal is not None:
        logw += dwell @ (sim-r).sum(axis=1)
    if not np.isfinite(total).all() or not np.isfinite(logw).all():
        raise FloatingPointError("nonfinite path functional")
    return JumpEnsemble(starts, final, events, dwell, total, logw, end)
