"""Scalar and coupled SDEs. Callbacks in this module take (x, t) in that order."""
import numpy as np

from ..core import Trajectory, integer, positive
from ..integrators._increments import euler, heun, milstein
from .ensemble import EnsembleMoments, polynomial
from .vector import linear, linear_transition, solve_vector


def _vector(value, paths):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("expected a finite real scalar or one value per path")
    return np.broadcast_to(a.astype(float, copy=False), (paths,))


def _eval(fn, x, t):
    return _vector(fn(x, t) if callable(fn) else fn, len(x))


def convert_drift(drift, diffusion, diffusion_dx, *, source, target):
    """Convert scalar drift using a_I = a_S + b * db/dx / 2."""
    if {source, target} != {"ito", "stratonovich"}:
        raise ValueError("choose distinct ito and stratonovich conventions")
    sign = .5 if target == "ito" else -.5

    def converted(x, t):
        a, b, db = (fn(x, t) if callable(fn) else fn for fn in
                    (drift, diffusion, diffusion_dx))
        return a + sign*b*db

    return converted


def solve(drift, diffusion, x0, *, dt, steps, paths=1, stride=1, method="euler",
          diffusion_dx=None, seed=None, noise=None, backend="cpu"):
    """Integrate independent scalar paths with coefficients f(x,t), b(x,t).

    Euler and Milstein use Itô drift. Heun uses Stratonovich drift. Milstein
    uses a derivative-free directional increment unless diffusion_dx is given.
    Supply standard normals in (steps, paths) order for coupled simulations.
    The initial value is scalar or one value per path. The output contains
    time zero and the end of each stride. Only the CPU backend is supported.
    """
    if backend != "cpu":
        raise ValueError("scalar callbacks currently run on cpu")
    if method not in ("euler", "milstein", "heun"):
        raise ValueError("choose euler, milstein or heun")
    if diffusion_dx is not None and method != "milstein":
        raise ValueError("diffusion_dx is used only by milstein")
    h, n = positive(dt, "dt"), integer(steps, "steps")
    p, stride = integer(paths, "paths"), integer(stride, "stride")
    positive(n*h, "duration")
    if n % stride:
        raise ValueError("stride must divide steps")
    if noise is not None:
        if seed is not None:
            raise ValueError("supply one of noise and seed")
        noise = np.asarray(noise)
        if (noise.shape != (n, p) or noise.dtype.kind not in "fiu" or
                not np.isfinite(noise).all()):
            raise ValueError("supply standard normals with shape (steps, paths)")
    rng = np.random.default_rng(seed)
    root = np.sqrt(h)
    x = _vector(x0, p).copy()
    out = np.empty((n//stride+1, p))
    out[0] = x
    batch = max(1, min(4096, 2**20//p))
    for start in range(0, n, batch):
        size = min(batch, n-start)
        z = (rng.standard_normal((size, p)) if noise is None else
             np.asarray(noise[start:start+size], dtype=float))
        for i, draw in enumerate(z, start):
            t, dw = i*h, root*draw
            a, b = _eval(drift, x, t), _eval(diffusion, x, t)
            dx = euler(a, dw*b, h)
            if method == "heun":
                pred = x+dx
                dx = heun(dx, _eval(drift, pred, (i+1)*h),
                          dw*_eval(diffusion, pred, (i+1)*h), h)
            elif method == "milstein":
                if diffusion_dx is None:
                    correction = (_eval(diffusion, x+root*b, t)-b)/root
                else:
                    correction = b*_eval(diffusion_dx, x, t)
                dx += milstein(correction, dw, h)
            x = x+dx
            if not np.isfinite(x).all():
                raise FloatingPointError("nonfinite SDE state, check coefficients and time step")
            if (i+1) % stride == 0:
                out[(i+1)//stride] = x
    return Trajectory(np.arange(n//stride+1)*(stride*h), out)


__all__ = [
    "solve", "convert_drift", "polynomial", "linear", "linear_transition",
    "solve_vector", "EnsembleMoments",
]
