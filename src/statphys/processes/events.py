"""Discrete states, point processes and random clocks."""
import numpy as np

from ..backends.cpp import kernels
from ..core import Trajectory, finite, integer, positive
from ..kinetics import _probability
from ..random import native_seed


def _grid(steps, dt, paths):
    n, p = integer(steps, "steps"), integer(paths, "paths")
    h = positive(dt, "dt")
    positive(n*h, "duration")
    return np.arange(n+1)*h, p


def _draw(fn, rng, count, name):
    values = np.asarray(fn(rng, count))
    if (values.shape != (count,) or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()):
        raise ValueError(f"{name}(rng, size) must return a finite real vector of length size")
    return values.astype(float, copy=False)


def markov_chain(transition, initial, *, steps, paths=1, dt=1., seed=None):
    """Discrete-time finite chain with row-stochastic transition matrix."""

    times, p = _grid(steps, dt, paths)
    a = np.asarray(transition)
    if (a.ndim != 2 or not a.size or a.shape[0] != a.shape[1] or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or (a < 0).any()):
        raise ValueError("expected a finite nonnegative square transition matrix")
    cdf = np.cumsum(a, axis=1, dtype=float)
    if not np.allclose(cdf[:, -1], 1., atol=1.e-12, rtol=0):
        raise ValueError("transition rows must sum to one")
    cdf /= cdf[:, -1:]
    rng = np.random.default_rng(seed)
    if np.ndim(initial) == 0:
        start = integer(initial, "initial", 0)
        if start >= len(a):
            raise ValueError("initial state out of range")
        states = np.full(p, start, dtype=np.int64)
    else:
        states = rng.choice(len(a), size=p, p=_probability(initial, len(a)))
    return Trajectory(times, kernels().markov_chain(cdf, states, steps, native_seed(rng)))


def poisson_process(steps, *, dt, rate=None, cumulative_rate=None, paths=1, seed=None):
    """Poisson counts from scalar or piecewise constant rates, or integrated intensity.

    A rate vector supplies one rate per interval. A matrix supplies one per
    interval and path, allowing random exogenous intensity records (Cox process).
    """
    t, p = _grid(steps, dt, paths)
    if (rate is None) == (cumulative_rate is None):
        raise ValueError("supply exactly one of rate and cumulative_rate")
    if cumulative_rate is not None:
        values = np.asarray(cumulative_rate(t) if callable(cumulative_rate) else cumulative_rate)
        if (values.shape != t.shape or values.dtype.kind not in "fiu" or values[0] != 0
                or not np.isfinite(values).all()):
            raise ValueError("cumulative_rate must provide a finite vector starting at zero")
        intensity = np.diff(values.astype(float))[:, None]
    else:
        a = np.asarray(rate)
        if a.dtype.kind not in "fiu" or a.shape not in ((), (steps,), (steps, p)):
            raise ValueError("expected a scalar, (steps,) or (steps, paths) rate")
        intensity = (a[:, None] if a.ndim == 1 else a)*float(dt)
    if not np.isfinite(intensity).all() or np.any(intensity < 0):
        raise ValueError("expected finite nonnegative interval intensities")
    x = np.zeros((steps+1, p), dtype=np.int64)
    x[1:] = np.random.default_rng(seed).poisson(intensity, size=(steps, p))
    np.cumsum(x, axis=0, out=x)
    if np.any(x < 0):
        raise OverflowError("event count exceeds int64 range")
    return Trajectory(t, x)


def poisson_arrivals(t_end, *, rate, upper_bound=None, seed=None, max_events=10_000_000):
    """Sorted arrival times. A vectorized rate(t) needs a global thinning bound."""
    end, cap = positive(t_end, "t_end"), integer(max_events, "max_events")
    if callable(rate):
        if upper_bound is None:
            raise ValueError("a callable rate requires an upper_bound")
        bound = positive(upper_bound, "upper_bound")
    else:
        if upper_bound is not None:
            raise ValueError("upper_bound is only used for thinning")
        bound = finite(rate, "rate", minimum=0)
    rng = np.random.default_rng(seed)
    count = rng.poisson(bound*end)
    if count > cap:
        raise RuntimeError("max_events exceeded by candidate arrivals")
    times = np.sort(rng.uniform(0., end, count))
    if callable(rate):
        intensity = np.asarray(rate(times))
        if (intensity.shape not in ((), times.shape) or intensity.dtype.kind not in "fiu"
                or not np.isfinite(intensity).all() or (intensity < 0).any()
                or (intensity > bound).any()):
            raise ValueError("intensity must be finite and lie in [0, upper_bound]")
        times = times[rng.random(count)*bound < intensity]
    return times


def compound_poisson(steps, *, dt, rate, jump, paths=1, seed=None, max_events=10_000_000):
    """Sum independent jump(rng, size) marks for all Poisson arrivals."""
    rng = np.random.default_rng(seed)
    counts = poisson_process(steps, dt=dt, rate=rate, paths=paths, seed=rng)
    total = sum(map(int, counts.x[-1]))
    if total > integer(max_events, "max_events"):
        raise RuntimeError("max_events exceeded by total jump count")
    x = np.zeros_like(counts.x, dtype=float)
    if total:
        per_bin = np.diff(counts.x, axis=0).ravel()
        active = per_bin > 0
        offsets = np.cumsum(per_bin[active])-per_bin[active]
        marks = _draw(jump, rng, total, "jump")
        x[1:].reshape(-1)[active] = np.add.reduceat(marks, offsets)
        np.cumsum(x, axis=0, out=x)
    return Trajectory(counts.t, x)


def renewal_times(t_end, *, waiting, seed=None, max_events=10_000_000):
    """Ordinary renewal process started at zero, returning event times in (0, t_end]."""
    end, cap = positive(t_end, "t_end"), integer(max_events, "max_events")
    rng = np.random.default_rng(seed)
    blocks = []
    elapsed = 0.
    count = 0
    while True:
        waits = _draw(waiting, rng, min(1024, cap-count+1), "waiting")
        if np.any(waits <= 0):
            raise ValueError("waiting times must be positive")
        times = elapsed+np.cumsum(waits)
        take = np.searchsorted(times, end, side="right")
        if take and (times[0] <= elapsed or np.any(np.diff(times[:take]) <= 0)):
            raise FloatingPointError("waiting time below clock resolution")
        if count+take > cap:
            raise RuntimeError("max_events exceeded by renewal process")
        blocks.append(times[:take])
        if take < len(times):
            return np.concatenate(blocks)
        elapsed = times[-1]
        count += take


def continuous_time_random_walk(steps, *, dt, waiting, jump, paths=1, seed=None,
                                max_events=10_000_000):
    """Observe independent scalar renewal walks. A jump occurs after each wait."""
    t, p = _grid(steps, dt, paths)
    rng = np.random.default_rng(seed)
    x = np.empty((steps+1, p))
    for j in range(p):
        times = renewal_times(t[-1], waiting=waiting, seed=rng, max_events=max_events)
        marks = _draw(jump, rng, len(times), "jump") if len(times) else np.empty(0)
        levels = np.r_[0., np.cumsum(marks)]
        x[:, j] = levels[np.searchsorted(times, t, side="right")]
    return Trajectory(t, x)
