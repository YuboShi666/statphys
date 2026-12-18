"""Exact scalar observation laws for free, conditioned and interrupted motion."""
import numpy as np

from ..backends.cpp import kernels
from ..core import Trajectory, finite, integer
from ..random import native_seed
from .events import _grid


def brownian_bridge(steps, *, dt, start=0., end=0., diffusion=1., paths=1, seed=None):
    """Brownian motion with Var(dx)=2 D dt conditioned on two fixed endpoints."""
    t, p = _grid(steps, dt, paths)
    x0, x1 = finite(start, "start"), finite(end, "end")
    sigma = np.sqrt(2*finite(diffusion, "diffusion", minimum=0)*dt)
    x = np.empty((steps+1, p))
    x[0] = x0
    x[1:] = np.random.default_rng(seed).normal(scale=sigma, size=(steps, p))
    np.cumsum(x, axis=0, out=x)
    x += (t/t[-1])[:, None]*(x1-x[-1])
    x[-1] = x1
    return Trajectory(t, x)


def resetting_brownian(steps, *, dt, rate, diffusion=1., initial=0., reset_to=0.,
                        paths=1, seed=None):
    """Free Brownian motion with instantaneous Poisson resets to a fixed site."""
    t, p = _grid(steps, dt, paths)
    r = finite(rate, "rate", minimum=0)
    target = finite(reset_to, "reset_to")
    d = finite(diffusion, "diffusion", minimum=0)
    rng = np.random.default_rng(seed)
    x = np.empty((steps+1, p))
    x[0] = finite(initial, "initial")
    # The time since the last reset in one interval is a clipped exponential.
    # Only noise after that event contributes to the endpoint.
    for k in range(steps):
        if r == 0:
            base, age = x[k], dt
        else:
            age = rng.exponential(1/r, size=p)
            base = np.where(age < dt, target, x[k])
            np.minimum(age, dt, out=age)
        x[k+1] = base+np.sqrt(2*d*age)*rng.standard_normal(p)
    return Trajectory(t, x)


def telegraph_walk(steps, *, dt, rate, speed=1., initial=0., paths=1,
                   seed=None, max_events=10_000_000):
    """Exact finite-speed motion with symmetric start and Poisson direction flips."""

    t, p = _grid(steps, dt, paths)
    x = kernels().poisson_grid(True, steps, p, dt, finite(rate, "rate", minimum=0),
                             finite(speed, "speed", minimum=0), 0., finite(initial, "initial"),
                             integer(max_events, "max_events"), native_seed(seed))
    if not np.isfinite(x).all():
        raise FloatingPointError("walk exceeds floating point range")
    return Trajectory(t, x)


def jump_diffusion(steps, *, dt, rate, jump_mean=0., jump_std=1., drift=0.,
                   diffusion=1., initial=0., paths=1, seed=None):
    """Additive Brownian diffusion plus independent Gaussian-marked Poisson jumps."""
    t, p = _grid(steps, dt, paths)
    r, mu = finite(rate, "rate", minimum=0), finite(jump_mean, "jump_mean")
    std = finite(jump_std, "jump_std", minimum=0)
    drift = finite(drift, "drift")
    d = finite(diffusion, "diffusion", minimum=0)
    rng = np.random.default_rng(seed)
    x = np.empty((steps+1, p))
    x[0] = finite(initial, "initial")
    # Conditional on the number of jumps, their sum is exactly Gaussian.
    batch = max(1, 2**19//p)
    for k in range(1, steps+1, batch):
        block = x[k:k+batch]
        counts = rng.poisson(r*dt, size=block.shape)
        block[:] = drift*dt + mu*counts
        block += np.sqrt(2*d*dt+std**2*counts)*rng.standard_normal(block.shape)
    np.cumsum(x, axis=0, out=x)
    return Trajectory(t, x)
