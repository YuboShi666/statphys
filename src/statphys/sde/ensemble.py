"""Path-parallel CPU integration and deterministic ensemble reductions."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..backends.cpp import kernels
from ..core import Trajectory, integer, positive
from ..noise.gaussian import _real
from ..random import native_seed


@dataclass(frozen=True)
class EnsembleMoments:
    """Per-frame population covariance and mean across independent paths."""

    t: np.ndarray
    count: int
    mean: np.ndarray
    covariance: np.ndarray

    @property
    def variance(self):
        return self.covariance.diagonal(axis1=-2, axis2=-1)

    @property
    def sem(self):
        """One standard error of the mean using the unbiased sample variance."""
        if self.count < 2:
            raise ValueError("at least two independent paths are needed")
        return np.sqrt(self.variance/(self.count-1))


def _grid(dt, steps, paths, stride):
    h, n = positive(dt, "dt"), integer(steps, "steps")
    p, s = integer(paths, "paths"), integer(stride, "stride")
    positive(n*h, "duration")
    if n % s:
        raise ValueError("stride must divide steps")
    return h, n, p, s


def _draws(noise, seed, shape):
    if noise is None:
        return None
    if seed is not None:
        raise ValueError("supply one of noise and seed")
    z = _real(noise, "noise")
    if z.shape != shape:
        raise ValueError(f"expected standard normals of shape {shape}")
    return z


def _ordered(fn, blocks, workers):
    """Keep at most one pending block per worker, merging in path order."""
    if workers == 1:
        yield from map(fn, blocks)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for block in blocks:
            pending.append(pool.submit(fn, block))
            if len(pending) == workers:
                yield pending.popleft().result()
        for task in pending:
            yield task.result()


def _run(x, grid, a, b, shift, method, noise, seed, workers, store):

    h, n, p, s = grid
    workers = integer(workers, "workers")
    if workers > 256 or not isinstance(store, (bool, np.bool_)):
        raise ValueError("use at most 256 workers and a boolean store flag")
    d, frames = x.shape[1], 1+n//s
    m = b.shape[1] if method == -1 else 1
    draws = _draws(noise, seed, (n, p, m))
    key = native_seed(seed) if draws is None else 0
    t = np.arange(frames)*(s*h)
    result = np.empty((p, frames, d)) if store else None
    # Fixed groups make floating-point reductions independent of scheduling.
    width = min(128, (p+7)//8)
    if draws is not None:
        width = min(width, max(1, 2**20//(n*m)))
    empty = np.empty(0)

    def advance(start):
        end = min(start+width, p)
        z = empty if draws is None else draws[:, start:end].swapaxes(0, 1)
        values = result[start:end] if store else np.zeros((1, frames, d))
        scatter = empty if store else np.zeros((frames, d, d))
        kernels().sde_block(x[start:end], z, values, scatter, n, s, key, start,
                          a, b, shift, h, method)
        if not store:
            return end-start, values[0], scatter

    count = 0
    for block in _ordered(advance, range(0, p, width), workers):
        if store:
            continue
        size, center, scatter = block
        if count == 0:
            mean, m2 = center, scatter
        else:
            delta = center-mean
            m2 += scatter + (count*size/(count+size))*delta[:, :, None]*delta[:, None, :]
            mean += (size/(count+size))*delta
        count += size
    if store:
        return Trajectory(t, result.swapaxes(0, 1))
    if not np.isfinite(mean).all() or not np.isfinite(m2).all():
        raise FloatingPointError("ensemble moments exceed floating-point range")
    return EnsembleMoments(t, p, mean, m2/p)


def polynomial(drift, diffusion, x0, *, dt, steps, paths=1, stride=1, method="euler",
               seed=None, noise=None, workers=1, store=True):
    """Native scalar SDE with coefficients in increasing order of polynomial degree.

    Euler and Milstein take Itô drift. Heun takes Stratonovich drift.
    Noise is standard normal with shape (steps, paths). The trajectory matches
    solve(). With store=False the ensemble mean retains a final axis of size one.
    """
    grid = _grid(dt, steps, paths, stride)
    methods = ("euler", "heun", "milstein")
    if method not in methods:
        raise ValueError("choose euler, heun or milstein")
    a = np.atleast_1d(_real(drift, "drift"))
    b = np.atleast_1d(_real(diffusion, "diffusion"))
    if a.ndim != 1 or b.ndim != 1 or not a.size or not b.size:
        raise ValueError("coefficients must be nonempty vectors or constants")
    x = np.broadcast_to(_real(x0, "x0"), (grid[2],))[:, None]
    z = None if noise is None else np.asarray(noise)[..., None]
    out = _run(x, grid, a, b, np.empty(0), methods.index(method), z, seed, workers, store)
    if store:
        out.x = out.x[..., 0]
    return out
