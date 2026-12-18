"""Spin and oscillator models with incoming couplings J[i, j] from j to i."""
import numpy as np
from scipy.sparse import issparse

from ..backends.cpp import kernels
from ..core import Trajectory, finite, integer, positive
from ..random import native_seed


def kinetic_ising(initial, coupling, temperature, *, sweeps, field=0., stride=1, seed=None):
    """Asynchronous heat bath with a dense directed matrix. One sweep is N trials."""

    s = np.asarray(initial)
    j = np.asarray(coupling, float)
    if s.ndim != 1 or not s.size or not np.isin(s, [-1, 1]).all():
        raise ValueError("expected a vector of Ising spins")
    if j.shape != (s.size, s.size) or not np.isfinite(j).all() or np.diag(j).any():
        raise ValueError("expected a finite square coupling with zero diagonal")
    bias = np.broadcast_to(np.asarray(field, float), s.shape)
    if not np.isfinite(bias).all():
        raise ValueError("invalid field")
    n, interval = integer(sweeps, "sweeps"), integer(stride, "stride")
    states = kernels().kinetic(s, j, bias, positive(temperature, "temperature"),
                             n, interval, native_seed(seed))
    return Trajectory(interval*np.arange(len(states)), states)


def heisenberg(initial, temperature, *, sweeps, coupling=1., seed=None):
    """Final state of a periodic classical Heisenberg magnet after heat-bath sweeps."""

    x = np.asarray(initial, float)
    if (x.ndim != 3 or x.shape[2] != 3 or min(x.shape) < 2 or
            not np.allclose(np.linalg.norm(x, axis=2), 1., atol=1e-10, rtol=0)):
        raise ValueError("provide unit vectors on a (rows, columns, 3) lattice")
    return kernels().heisenberg(x, finite(coupling, "coupling"), positive(temperature, "temperature"),
                               integer(sweeps, "sweeps"), native_seed(seed))


def kuramoto(initial, frequencies, *, coupling, dt, steps, diffusion=0., seed=None, stride=1):
    """Euler phases. Scalar coupling multiplies the mean field, matrices act directly."""
    x = np.asarray(initial, float)
    w = np.broadcast_to(np.asarray(frequencies, float), x.shape)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("expected finite phase and frequency vectors")
    if issparse(coupling):
        j = coupling.tocsr().astype(float)
        data = j.data
    else:
        j = data = np.asarray(coupling, float)
    if j.shape not in ((), (x.size, x.size)) or not np.isfinite(data).all():
        raise ValueError("expected scalar or square coupling")
    h = positive(dt, "dt")
    n, stride = integer(steps, "steps"), integer(stride, "stride")
    if n % stride:
        raise ValueError("stride must divide steps")
    sigma = np.sqrt(2*h*finite(diffusion, "diffusion", minimum=0))
    rng = np.random.default_rng(seed)
    out = np.empty((n//stride+1, x.size))
    out[0] = x = x % (2*np.pi)
    for k in range(1, n+1):
        z = np.exp(1j*x)
        local = j @ z if j.ndim else j*z.mean()
        dx = h*(w+(local*z.conjugate()).imag)
        if sigma:
            dx += sigma*rng.standard_normal(x.size)
        x = (x+dx) % (2*np.pi)
        if k % stride == 0:
            out[k//stride] = x
    return Trajectory(np.arange(len(out))*h*stride, out)
