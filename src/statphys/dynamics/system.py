"""General vector stochastic differential equations with matrix-valued noise."""
import numpy as np
from scipy import sparse

from ..backends.numpy import matrix_kick
from ..core import Trajectory, integer, positive
from ..integrators._increments import euler, heun


def solve_system(drift, diffusion, x0, *, dt, steps, method="euler", seed=None, noise=None,
                 stride=1, diagonal=False):
    """Integrate dx = f(t,x) dt + G(t,x) dW with G of shape (state, drivers).

    Euler uses Itô coefficients and Heun uses Stratonovich coefficients.
    The derivative-free stochastic Runge–Kutta scheme uses one Itô driver.
    Euler and Heun also accept a constant sparse diffusion or a vector
    amplitude with diagonal=True. Callbacks take (time, state).
    Store the initial state and every stride-th step.
    Optional noise contains standard normal draws, with shape (steps, drivers).
    """
    h, n = positive(dt, "dt"), integer(steps, "steps")
    stride = integer(stride, "stride")
    if n % stride:
        raise ValueError("stride must divide steps")
    x = np.asarray(x0, float).copy()
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite initial vector")
    if method not in ("euler", "heun", "srk"):
        raise ValueError("choose euler, heun or srk")
    if diagonal or sparse.issparse(diffusion):
        from ..sde import solve_vector

        def single(fn):
            return (lambda state, t: fn(t, state[0])) if callable(fn) else fn

        draws = None
        if noise is not None:
            draws = np.asarray(noise, float)
            if draws.ndim != 2:
                raise ValueError("expected a (steps, drivers) noise array")
            draws = draws[:, None, :]
        out = solve_vector(single(drift), single(diffusion), x, dt=h, steps=n,
                           method=method, stride=stride, diagonal=diagonal,
                           seed=seed, noise=draws)
        return Trajectory(out.t, out.x[:, 0])
    g0 = np.asarray(diffusion(0., x), float)
    if g0.ndim != 2 or g0.shape[0] != len(x) or not g0.shape[1]:
        raise ValueError("diffusion must return a (state, drivers) matrix")
    m = g0.shape[1]
    if method == "srk" and m != 1:
        raise ValueError("srk requires a single Wiener driver")
    if noise is not None:
        noise = np.asarray(noise, float)
        if noise.shape != (n, m) or not np.isfinite(noise).all():
            raise ValueError("invalid standard normals")
    rng = np.random.default_rng(seed)

    def checked(a, shape):
        a = np.asarray(a, float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("incorrect coefficient shape or nonfinite value")
        return a

    times = np.arange(0, n+1, stride)*h
    values = np.empty((len(times), len(x)))
    values[0] = x
    root = np.sqrt(h)
    for i in range(n):
        t = i*h
        f = checked(drift(t, x), x.shape)
        g = checked(g0 if i == 0 else diffusion(t, x), g0.shape)
        dw = root*(rng.standard_normal(m) if noise is None else noise[i])
        dx = euler(f, matrix_kick(g, dw), h)
        if method == "heun":
            pred = x + dx
            f1 = checked(drift((i+1)*h, pred), x.shape)
            g1 = checked(diffusion((i+1)*h, pred), g.shape)
            dx = heun(dx, f1, matrix_kick(g1, dw), h)
        elif method == "srk":
            probe = x + h*f + root*g[:, 0]
            dg = checked(diffusion(t, probe), g.shape)[:, 0]-g[:, 0]
            dx += dg*((dw[0]**2-h)/(2*root))
        x = x + dx
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite state encountered")
        if (i+1) % stride == 0:
            values[(i+1)//stride] = x
    return Trajectory(times, values)
