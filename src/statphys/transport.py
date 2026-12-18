"""Independent isotropic walks. Axis order is time, path, coordinate."""
from operator import index

import numpy as np

from .core import Trajectory
from .dynamics.langevin import _positive, fast_langevin


def _shape(paths, dimensions):
    shape = index(paths), index(dimensions)
    if min(shape) < 1:
        raise ValueError("paths and dimensions must be positive")
    return shape


def random_walk(steps, *, paths=1, dimensions=1, length=1., dt=1., stride=1, seed=None):
    """Symmetric nearest-neighbour lattice walk, grouped exactly by multinomial counts."""
    paths, d = _shape(paths, dimensions)
    steps, stride = index(steps), index(stride)
    if steps < 1 or stride < 1 or steps % stride:
        raise ValueError("stride must divide positive steps")
    h, scale = _positive(dt, "dt"), _positive(length, "length")
    rng = np.random.default_rng(seed)
    frames = steps // stride
    x = np.zeros((frames+1, paths, d))
    if d == 1:
        x[1:, :, 0] = 2.*rng.binomial(stride, .5, (frames, paths)) - stride
    else:
        # Bound temporary storage for long trajectories.
        batch = max(1, 500000 // (paths*d))
        for i in range(0, frames, batch):
            size = min(batch, frames-i)
            counts = rng.multinomial(stride, np.full(2*d, .5/d), (size, paths))
            x[i+1:i+size+1] = counts[..., :d] - counts[..., d:]
    np.cumsum(x, axis=0, out=x)
    x *= scale
    return Trajectory(np.arange(frames+1)*(stride*h), x)


def brownian(steps, *, dt, diffusion=1., paths=1, dimensions=1, stride=1,
             workers=1, seed=None):
    """Exact free Brownian motion on the saved time grid."""
    shape = _shape(paths, dimensions)
    steps, stride = index(steps), index(stride)
    if steps < 1 or stride < 1 or steps % stride:
        raise ValueError("stride must divide positive steps")
    return fast_langevin("overdamped", np.zeros(shape), steps=steps//stride,
                         dt=dt*stride, temperature=diffusion, workers=workers, seed=seed)


def msd(positions):
    """Ensemble mean squared displacement from the initial time."""
    x = np.asarray(positions, float)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite (time, paths, dimensions) positions")
    delta = x-x[0]
    return np.einsum("tpd,tpd->t", delta, delta)/x.shape[1]
