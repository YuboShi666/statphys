"""Explicit stochastic steps with user-supplied Wiener increments."""
import numpy as np
from scipy import sparse

from ..backends.numpy import matrix_kick
from ..core import finite, positive, real_array
from ._increments import euler, heun, milstein


def _driver_shape(x, diffusion, diagonal):
    if not isinstance(diagonal, (bool, np.bool_)):
        raise TypeError("diagonal must be boolean")
    if diagonal:
        return x.shape
    if callable(diffusion) or x.ndim != 1 or np.ndim(diffusion) != 2:
        raise ValueError("use a vector state and a constant (state, drivers) matrix")
    rows, drivers = np.shape(diffusion)
    if rows != x.size or drivers < 1:
        raise ValueError("expected a (state, drivers) matrix")
    return (drivers,)


def _coefficient(fn, t, x, name, args):
    value = real_array(fn(t, x, *args) if callable(fn) else fn, name)
    return np.broadcast_to(value, x.shape)


def _validate_method(method, diagonal, diffusion_dx):
    if method == "milstein":
        if not diagonal or diffusion_dx is None:
            raise ValueError("Milstein requires local diagonal noise and diffusion_dx")
    elif diffusion_dx is not None:
        raise ValueError("diffusion_dx is only used for Milstein")


class _Stepper:
    def step(self, x, *, drift, diffusion, dt, dW, t=0., diagonal=True, diffusion_dx=None,
             backend="numpy", args=()):
        """Advance one step with dW of variance dt. Callables take (t, x).

        In diagonal mode pass scalar or broadcastable coefficients and one
        independent increment per state element. For a constant dense or sparse
        diffusion matrix set diagonal=False and pass one increment per column.
        Use backend="numba" to compile diagonal steps on arrays. Additional
        positional args are passed to all coefficient functions.
        """
        h, t = positive(dt, "dt"), finite(t, "t")
        x = real_array(x, "state").view()
        x.flags.writeable = False
        dw = real_array(dW, "dW")
        if not x.size or dw.shape != _driver_shape(x, diffusion, diagonal):
            raise ValueError("empty state or incorrect shape for dW")
        _validate_method(self.method, diagonal, diffusion_dx)
        if not isinstance(args, tuple):
            raise TypeError("args must be a tuple")
        if backend == "numba":
            from ..backends.numba import prepare

            advance = prepare(self.method, drift, diffusion, diffusion_dx, x, diagonal, args)
            return advance(x, h, 0, 1, dw[None, ...], None, t)
        if backend != "numpy":
            raise ValueError("choose backend='numpy' or 'numba'")
        f = _coefficient(drift, t, x, "drift", args)
        if diagonal:
            g = _coefficient(diffusion, t, x, "diffusion", args)
            kick = g * dw
        else:
            if sparse.issparse(diffusion):
                if diffusion.dtype.kind not in "fiu":
                    raise ValueError("diffusion must be real")
                g = diffusion
            else:
                g = real_array(diffusion, "diffusion")
            kick = matrix_kick(g, dw)
        dx = euler(f, kick, h)
        if self.method == "heun":
            pred = np.asarray(x + dx)
            pred.flags.writeable = False
            f1 = _coefficient(drift, t + h, pred, "drift", args)
            if callable(diffusion):
                kick = _coefficient(diffusion, t + h, pred, "diffusion", args) * dw
            dx = heun(dx, f1, kick, h)
        elif self.method == "milstein":
            dg = _coefficient(diffusion_dx, t, x, "diffusion_dx", args)
            dx = dx + milstein(g * dg, dw, h)
        result = np.asarray(x + dx)
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite integration step")
        return result

    def run(self, drift, diffusion, x0, *, dt, steps, **options):
        """Repeat this step using the sampling and storage options of integrators.solve."""
        from .run import solve

        return solve(drift, diffusion, x0, method=self, dt=dt, steps=steps, **options)


class EulerMaruyama(_Stepper):
    """First-order drift with a left-point Itô stochastic increment."""

    method = "euler"


class Heun(_Stepper):
    """Stratonovich predictor and corrector using the same Wiener increment."""

    method = "heun"


class Milstein(_Stepper):
    """Itô Milstein step for independent local amplitudes g_i(t, x_i).

    Supply diffusion_dx as the componentwise derivative of g_i with respect
    to x_i. The drift may depend on all coordinates.
    """

    method = "milstein"
