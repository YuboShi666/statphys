"""Integer jumps with competing clocks and fixed-step Poisson approximations."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..backends.cpp import kernels
from ..core import Trajectory, integer, positive, real_array
from ..random import native_seed


@dataclass(frozen=True)
class JumpTrajectory:
    """Initial state at zero followed by one row per event. channels[k] leads to x[k+1]."""

    t: np.ndarray
    x: np.ndarray
    channels: np.ndarray
    end: float

    def at(self, times):
        """Sample the right-continuous path, including the last holding interval."""
        t = np.asarray(times, float)
        if not np.isfinite(t).all() or (t < 0).any() or (t > self.end).any():
            raise ValueError("time outside simulated interval")
        return self.x[np.searchsorted(self.t, t, side="right")-1]

    def time_average(self):
        """Residence-weighted state mean over the complete horizon."""
        return np.diff(self.t, append=self.end) @ self.x/self.end


def _integers(values, ndim):
    a = np.asarray(values)
    if (a.ndim != ndim or not a.size or a.dtype.kind not in "iu"
            or (a.dtype.kind == "u" and int(a.max()) > np.iinfo(np.int64).max)):
        raise ValueError("expected an array of signed 64-bit representable integers")
    return a.astype(np.int64, copy=True)


@dataclass(frozen=True)
class AffineRates:
    """Channel intensities bias + linear @ state. No automatic clipping."""

    bias: np.ndarray
    linear: np.ndarray

    def __post_init__(self):
        b, a = real_array(self.bias, "bias"), real_array(self.linear, "linear")
        if b.ndim != 1 or a.ndim != 2 or not a.size or len(b) != len(a):
            raise ValueError("expected one bias and coefficient row per channel")
        object.__setattr__(self, "bias", b.copy())
        object.__setattr__(self, "linear", a.copy())

    def __call__(self, state):
        return self.bias + np.asarray(state) @ self.linear.T

    def _simulate(self, x, delta, end, cap, seed):

        t, states, channels = kernels().affine_jumps(
            x, delta, self.bias, self.linear, end, cap, native_seed(seed))
        return JumpTrajectory(t, states, channels, end)


@dataclass(frozen=True)
class JumpSummary:
    """Final counts and residence-weighted means, without an event log."""

    final_state: np.ndarray
    events: int
    end: float
    mean: np.ndarray

    def time_average(self):
        """Include the final holding interval, even for an absorbing state."""
        return self.mean


def _changes(changes, layout):
    if not sparse.issparse(changes):
        return _integers(changes, 2)
    if (changes.ndim != 2 or changes.format not in ("csr", "csc") or
            not min(changes.shape) or changes.dtype.kind not in "iu"):
        raise ValueError("expected a canonical CSR or CSC integer change matrix")
    changes.check_format(full_check=True)
    if not changes.has_canonical_format:
        raise ValueError("use sorted indices without duplicate entries")
    if changes.nnz:
        _integers(changes.data, 1)
    return changes.astype(np.int64).asformat(layout)


def tau_leap(initial, changes, rates, *, dt, steps, paths=1, stride=1,
             lower_bound=0, seed=None):
    """Explicit Poisson tau-leaping with hazards frozen at each left endpoint.

    rates(states) receives a (paths, dimension) array and returns a vector
    or (paths, channels) matrix. A violated lower bound aborts the entire run.
    Set lower_bound=None for signed coordinates. No rejection or truncation.
    Changes may be a canonical CSR or CSC integer matrix (channels, state).
    """
    n, p, s = integer(steps, "steps"), integer(paths, "paths"), integer(stride, "stride")
    h = positive(dt, "dt")
    positive(n*h, "duration")
    if n % s:
        raise ValueError("stride must divide steps")
    x0 = _integers(initial, 1)
    delta = _changes(changes, "csc")
    compressed = sparse.issparse(delta)
    m, d = delta.shape
    if len(x0) != d:
        raise ValueError("one change vector per channel is required")
    if lower_bound is not None:
        bound = np.broadcast_to(_integers(np.atleast_1d(lower_bound), 1), (d,))
        if np.any(x0 < bound):
            raise ValueError("initial state below lower_bound")
    rng = np.random.default_rng(seed)
    x = np.broadcast_to(x0, (p, d))
    history = np.empty((1+n//s, p, d), dtype=np.int64)
    history[0] = x
    # A conservative bound avoids wrapped intermediate products in integer matmul.
    columns = (delta.data[a:b] for a, b in zip(delta.indptr, delta.indptr[1:])) if compressed else delta.T
    limit = np.iinfo(np.int64).max//max(1, max(sum(abs(int(y)) for y in col)
                                               for col in columns))
    for i in range(n):
        x.flags.writeable = False
        a = real_array(rates(x) if callable(rates) else rates, "rates")
        if a.shape not in ((m,), (p, m)) or np.any(a < 0):
            raise ValueError("supply nonnegative hazards for every channel")
        draws = rng.poisson(h*a, size=(p, m))
        if draws.max() > limit:
            raise OverflowError("leap increments may exceed int64 range")
        diff = (delta.T @ draws.T).T if compressed else draws @ delta
        new = x + diff
        if (((diff > 0) & (new < x)) | ((diff < 0) & (new > x))).any():
            raise OverflowError("state outside int64 range")
        if lower_bound is not None and np.any(new < bound):
            raise ValueError(f"leap {i+1} crossed lower_bound, refine dt or use jump_process")
        x = new
        if (i+1) % s == 0:
            history[(i+1)//s] = x
    return Trajectory(np.arange(len(history))*(h*s), history)


def jump_process(initial, changes, rates, t_end, *, seed=None, max_events=1_000_000,
                 store=True):
    """Gillespie direct method with time-homogeneous state-dependent hazards.

    changes[j] is the vector added by channel j. rates(x) returns one intensity
    per channel and must assign zero to forbidden jumps. States may be signed.
    Dense and canonical CSR or CSC integer changes are supported. With
    store=False return JumpSummary in space independent of event count.
    The direct clock still scans all channels. Sparse or summary runs use
    NumPy, whose random stream differs from the dense native AffineRates path.
    """
    x = _integers(initial, 1)
    delta = _changes(changes, "csr")
    compressed = sparse.issparse(delta)
    if not isinstance(store, (bool, np.bool_)):
        raise ValueError("store must be boolean")
    if delta.shape[1] != x.size:
        raise ValueError("one change vector per channel is required")
    end, cap = positive(t_end, "t_end"), integer(max_events, "max_events")
    if store and not compressed and isinstance(rates, AffineRates):
        return rates._simulate(x, delta, end, cap, seed)
    rng = np.random.default_rng(seed)
    times, states, events = [0.], [x], []
    count, clock = 0, 0.
    if not store:
        area = np.zeros(x.size)
        last = np.zeros(x.size)
    while clock < end:
        view = x.view()
        view.flags.writeable = False
        a = np.asarray(rates(view))
        if (a.shape != (delta.shape[0],) or a.dtype.kind not in "iuf" or
                not np.isfinite(a).all() or (a < 0).any()):
            raise ValueError("rates must give one nonnegative finite hazard per channel")
        cumulative = np.cumsum(a, dtype=float)
        total = cumulative[-1]
        if total == 0:
            break
        if not np.isfinite(total) or ((np.diff(cumulative) == 0) & (a[1:] > 0)).any():
            raise FloatingPointError("hazard range exceeds double precision")
        time = clock+rng.exponential()/total
        if time > end:
            break
        if time <= clock:
            raise FloatingPointError("waiting time below clock resolution")
        if count >= cap:
            raise RuntimeError("max_events exceeded, path not returned")
        threshold = min(rng.random()*total, np.nextafter(total, 0.))
        j = int(np.searchsorted(cumulative, threshold, side="right"))
        if compressed:
            lo, hi = delta.indptr[j:j+2]
            idx, change = delta.indices[lo:hi], delta.data[lo:hi]
        else:
            idx, change = slice(None), delta[j]
        old = x[idx]
        new = old + change
        if (((change > 0) & (new < old)) | ((change < 0) & (new > old))).any():
            raise OverflowError("state outside int64 range")
        if store:
            x = x.copy()
            times.append(time)
            states.append(x)
            events.append(j)
        else:
            # Only integrate the coordinates that change at this event.
            area[idx] += old*(time-last[idx])
            last[idx] = time
        x[idx] = new
        count += 1
        clock = time
    if not store:
        return JumpSummary(x, count, end, (area+x*(end-last))/end)
    return JumpTrajectory(np.array(times), np.asarray(states), np.array(events, dtype=np.int64), end)
