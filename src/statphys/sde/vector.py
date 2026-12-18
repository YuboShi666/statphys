"""Coupled diffusions, exact affine transitions and correlated Wiener drivers."""
import numpy as np
from scipy import sparse
from scipy.linalg import expm

from ..backends.numpy import matrix_kick
from ..core import Trajectory, positive
from ..integrators._increments import euler, milstein
from ..noise.gaussian import _matrix_root, _real
from .ensemble import _draws, _grid, _run


def _initial(x0, paths):
    x = _real(x0, "x0")
    if x.ndim not in (1, 2) or not x.size or (x.ndim == 2 and len(x) != paths):
        raise ValueError("expected x0 of shape (state,) or (paths, state)")
    return np.broadcast_to(x, (paths, x.shape[-1]))


def _drivers(cov, m):
    if cov is None:
        return None
    a = _real(cov, "driver_cov")
    if a.shape != (m, m):
        raise ValueError("driver_cov must match the number of Wiener drivers")
    return _matrix_root(a, symmetric=True)


def solve_vector(drift, diffusion, x0, *, dt, steps, paths=1, stride=1, method="euler",
                 driver_cov=None, seed=None, noise=None, diagonal=False, diffusion_dx=None):
    """Batched vector SDEs with drift (d,) and diffusion (d,m), optionally per path.

    Each callback receives x of shape (paths,d) and scalar t. Use Euler for
    Itô coefficients or Heun for Stratonovich coefficients. Supplied noise
    contains independent standard normals before applying driver_cov.
    When diagonal=True, use a scalar, (d,) or (paths,d) noise amplitude.
    A constant SciPy sparse (d,m) diffusion is also accepted. Both options
    avoid dense state-by-driver matrices. A supplied driver_cov is dense.

    Milstein requires independent drivers and local Itô amplitudes g_i(x_i,t).
    Set diagonal=True and supply diffusion_dx = dg_i/dx_i. Drift may couple
    sites. The solver cannot verify locality of user-defined functions.
    """
    h, n, p, s = _grid(dt, steps, paths, stride)
    if method not in ("euler", "heun", "milstein"):
        raise ValueError("choose euler, heun or local diagonal milstein")
    if method == "milstein":
        if not diagonal or driver_cov is not None or diffusion_dx is None:
            raise ValueError("milstein requires local diagonal noise, diffusion_dx and independent drivers")
    elif diffusion_dx is not None:
        raise ValueError("diffusion_dx is only used by milstein")
    x = _initial(x0, p).copy()
    d = x.shape[1]

    def coefficients(fn, name, x, t):
        x.flags.writeable = False
        return _real(fn(x, t) if callable(fn) else fn, name)

    sparse_noise = sparse.issparse(diffusion)
    if sparse_noise:
        if diagonal or diffusion.ndim != 2 or diffusion.shape[0] != d or not diffusion.shape[1]:
            raise ValueError("expected a sparse (d,m) diffusion without diagonal=True")
        if diffusion.dtype.kind not in "fiu":
            raise TypeError("sparse diffusion must be real")
        g0 = diffusion.astype(float).tocsr()
        if not np.isfinite(g0.data).all():
            raise ValueError("nonfinite sparse diffusion")
        m = g0.shape[1]
    else:
        g0 = coefficients(diffusion, "diffusion", x, 0.)
        if diagonal:
            if g0.shape not in ((), (d,), (p, d)):
                raise ValueError("expected scalar, (d,) or (paths,d) diagonal noise")
            m = d
        else:
            if g0.ndim not in (2, 3) or not g0.size or g0.shape[-2] != d:
                raise ValueError("expected diffusion of shape (d,m) or (paths,d,m)")
            m = g0.shape[-1]
    root = _drivers(driver_cov, m)
    draws = _draws(noise, seed, (n, p, m))
    rng = np.random.default_rng(seed)

    def increment(state, time, dw, first=None):
        f = coefficients(drift, "drift", state, time)
        if f.shape not in ((d,), (p, d)):
            raise ValueError("inconsistent drift dimensions")
        if sparse_noise:
            return euler(f, matrix_kick(g0, dw), h)
        g = first if first is not None else coefficients(diffusion, "diffusion", state, time)
        if diagonal:
            if g.shape not in ((), (d,), (p, d)):
                raise ValueError("inconsistent diagonal diffusion dimensions")
            step = euler(f, g*dw, h)
            if method == "milstein":
                dg = coefficients(diffusion_dx, "diffusion_dx", state, time)
                if dg.shape not in ((), (d,), (p, d)):
                    raise ValueError("inconsistent local diffusion derivative dimensions")
                step += milstein(g*dg, dw, h)
            return step
        if g.shape not in ((d, m), (p, d, m)):
            raise ValueError("inconsistent diffusion dimensions")
        return euler(f, matrix_kick(g, dw), h)

    values = np.empty((1+n//s, p, d))
    values[0] = x
    for k in range(n):
        z = rng.standard_normal((p, m)) if draws is None else draws[k]
        dw = np.sqrt(h)*(z if root is None else z @ root.T)
        dx = increment(x, k*h, dw, g0 if k == 0 else None)
        if method == "heun":
            dx = .5*(dx + increment(x+dx, (k+1)*h, dw))
        x = x+dx
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite vector SDE state")
        if (k+1) % s == 0:
            values[(k+1)//s] = x
    return Trajectory(np.arange(len(values))*(s*h), values)


def _parameters(drift, diffusion, bias, driver_cov):
    a, b = _real(drift, "drift"), _real(diffusion, "diffusion")
    if a.ndim != 2 or not a.size or a.shape[0] != a.shape[1]:
        raise ValueError("drift must be a nonempty square matrix")
    if b.ndim != 2 or not b.size or len(b) != len(a):
        raise ValueError("diffusion must have one row per state")
    c = np.zeros(len(a)) if bias is None else _real(bias, "bias")
    if c.shape != (len(a),):
        raise ValueError("bias must have one entry per state")
    root = _drivers(driver_cov, b.shape[1])
    return a, b if root is None else b @ root, c


def _exact(a, b, c, h):
    # Van Loan on a short interval prevents overflow of the reverse-time
    # exponential for stiff stable systems. Compose independent innovations.
    d = len(a)
    scale = np.linalg.norm(a, np.inf)*h
    if not np.isfinite(scale):
        raise ValueError("drift times step exceeds floating-point range")
    doublings = int(np.ceil(np.log2(max(1., scale))))
    block = np.zeros((2*d+1, 2*d+1))
    block[:d, :d] = a
    block[:d, d:2*d] = b @ b.T
    block[d:2*d, d:2*d] = -a.T
    block[:d, -1] = c
    e = expm(block*np.ldexp(h, -doublings))
    f, u = e[:d, :d], e[:d, -1]
    q = e[:d, d:2*d] @ f.T
    for _ in range(doublings):
        q = q + f @ q @ f.T
        u = u + f @ u
        f = f @ f
    if not all(np.isfinite(v).all() for v in (f, u, q)):
        raise FloatingPointError("linear transition exceeds floating-point range")
    return f, u, .5*q+.5*q.T


def linear_transition(drift, diffusion, *, dt, bias=None, driver_cov=None):
    """Return exact F, u, Q for X(t+dt) = F X(t) + u + N(0,Q)."""
    return _exact(*_parameters(drift, diffusion, bias, driver_cov), positive(dt, "dt"))


def linear(drift, diffusion, x0, *, dt, steps, paths=1, stride=1, bias=None,
           driver_cov=None, method="exact", seed=None, noise=None, workers=1, store=True):
    """Native affine dX=(A X+c)dt+B dW. driver_cov gives Cov(dW)/dt.

    Standard normal inputs have shape (steps, paths, d) for exact transitions,
    or (steps, paths, m) for Euler and Heun, where B has shape (d,m).
    """
    grid = _grid(dt, steps, paths, stride)
    h, _, p, _ = grid
    a, b, c = _parameters(drift, diffusion, bias, driver_cov)
    x = _initial(x0, p)
    if x.shape[1] != len(a):
        raise ValueError("initial state dimension must match drift")
    if method == "exact":
        matrix, shift, q = _exact(a, b, c, h)
        factor = _matrix_root(q, symmetric=True)
    elif method in ("euler", "heun"):
        identity = np.eye(len(a))
        correction = identity if method == "euler" else identity+.5*h*a
        matrix = identity+h*(correction @ a)
        shift = h*(correction @ c)
        factor = np.sqrt(h)*(correction @ b)
    else:
        raise ValueError("choose exact, euler or heun")
    return _run(x, grid, matrix, factor, shift, -1, noise, seed, workers, store)
