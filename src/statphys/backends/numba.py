"""Optional, lazily imported CPU compiler for user-defined equations."""
from functools import lru_cache
from inspect import isfunction

import numpy as np

from ..core import real_array
from ..integrators import _increments
from ..interactions import phase_ring
from ..operators import periodic_laplacian

try:
    from numba import config, njit
    from numba.core.errors import NumbaError
    from numba.extending import is_jitted, overload
except ImportError as exc:
    raise ImportError(
        "backend='numba' requires a compatible Numba installation. "
        "Install the jit extra with python -m pip install -e '.[jit]' from the checkout."
    ) from exc


_euler = njit(inline="always")(_increments.euler)
_heun = njit(inline="always")(_increments.heun)
_milstein = njit(inline="always")(_increments.milstein)


def _require_jit():
    if config.DISABLE_JIT:
        raise RuntimeError("backend='numba' requires JIT compilation. Unset NUMBA_DISABLE_JIT.")


def _check_callback(fn):
    if not (isfunction(fn) or is_jitted(fn)):
        raise TypeError("provide a Python function or a Numba dispatcher, or use backend='numpy'")


@lru_cache(maxsize=64)
def _compile(fn):
    return fn if is_jitted(fn) else njit(boundscheck=True)(fn)


def _invoke(kernel, *inputs):
    try:
        return kernel(*inputs)
    except NumbaError as exc:
        raise TypeError(
            "Numba could not compile the equation. Use pure numerical functions "
            "with supported NumPy operations or select backend='numpy'."
        ) from exc


@njit
def _finite(x):
    for v in x.flat:
        if not np.isfinite(v):
            raise FloatingPointError("nonfinite value in compiled integration")


@njit
def _array(value):
    a = np.asarray(value)
    if a.dtype.kind != "f" and a.dtype.kind != "i" and a.dtype.kind != "u":
        raise ValueError("coefficients must be real")
    return np.asarray(a, dtype=np.float64)


@njit
def _neighbors(x, axis, angular, left, right, spacing):
    """Evaluate a periodic stencil along one axis, keeping replica axes separate."""
    a = _array(x)
    if not a.size or axis < -a.ndim or axis >= a.ndim:
        raise ValueError("expected a nonempty array and a valid site axis")
    if not (np.isfinite(left) and np.isfinite(right) and np.isfinite(spacing) and spacing > 0):
        raise ValueError("expected finite couplings and positive finite spacing")
    axis %= a.ndim
    stride = 1
    for d in range(axis + 1, a.ndim):
        stride *= a.shape[d]
    width = stride * a.shape[axis]
    src = np.ascontiguousarray(a).ravel()
    out = np.empty(a.size)
    for base in range(0, a.size, width):
        for k in range(width):
            i = base + k
            prev = i - stride if k >= stride else i + width - stride
            following = i + stride if k + stride < width else i + stride - width
            dl, dr = src[prev] - src[i], src[following] - src[i]
            if angular:
                out[i] = left * np.sin(dl) + right * np.sin(dr)
            else:
                out[i] = (dl + dr) / spacing / spacing
    return out.reshape(a.shape)


@overload(phase_ring)
def _phase_ring(theta, left=1., right=1., axis=-1):
    def impl(theta, left=1., right=1., axis=-1):
        return _neighbors(theta, axis, True, left, right, 1.)

    return impl


@overload(periodic_laplacian)
def _laplacian(x, axis=-1, spacing=1.):
    def impl(x, axis=-1, spacing=1.):
        return _neighbors(x, axis, False, 1., 1., spacing)

    return impl


def _coefficient(fn):
    if fn is None:
        @njit(inline="always")
        def constant(t, x, args, value):
            return value

        return constant

    evaluate = _compile(fn)

    @njit
    def field(t, x, args, value):
        # broadcast_to creates a read-only view for the user callback.
        a = _array(evaluate(t, np.broadcast_to(x, x.shape), *args))
        if a.ndim > x.ndim:
            raise ValueError("coefficient rank exceeds state rank")
        return np.broadcast_to(a, x.shape)

    return field


@lru_cache(maxsize=32)
def _kernel(method, generated, drift, diffusion, derivative):
    """Specialize on equations only. Numeric parameters stay runtime arguments."""
    f, g, dg = map(_coefficient, (drift, diffusion, derivative))
    heun, milstein = method == "heun", method == "milstein"

    @njit(boundscheck=True, nogil=True)
    def advance(x, dt, start, stop, frames, rng, t0, args, a, b, c):
        for i in range(start, stop):
            t = t0 + i * dt
            if generated:
                dw = np.sqrt(dt) * rng.standard_normal(x.shape)
            else:
                dw = frames[i - start]
            velocity = f(t, x, args, a)
            amplitude = g(t, x, args, b)
            dx = _euler(velocity, amplitude * dw, dt)
            if heun:
                predicted = x + dx
                _finite(predicted)
                dx = _heun(dx, f(t + dt, predicted, args, a),
                           g(t + dt, predicted, args, b) * dw, dt)
            elif milstein:
                dx = dx + _milstein(amplitude * dg(t, x, args, c), dw, dt)
            x = x + dx
            _finite(x)
        return x

    return advance


def prepare(method, drift, diffusion, diffusion_dx, x, diagonal, args):
    """Bind constants once per solve and share compiled code with manual steps."""
    _require_jit()
    if not x.ndim or not diagonal:
        raise ValueError("backend='numba' needs an array and diagonal noise. "
                         "Use backend='numpy' for scalar states and matrix diffusion.")
    callbacks, constants = [], []
    for name, source in (("drift", drift), ("diffusion", diffusion),
                         ("diffusion_dx", diffusion_dx)):
        if callable(source):
            _check_callback(source)
            callbacks.append(source)
            constants.append(None)
        else:
            if source is None and name != "diffusion_dx":
                raise ValueError(f"{name} must be a function or real coefficient")
            callbacks.append(None)
            a = real_array(0. if source is None else source, name)
            constants.append(float(a) if not a.ndim else np.broadcast_to(a, x.shape))

    def advance(state, dt, start, stop, frames, rng, t0):
        kernel = _kernel(method, rng is not None, *callbacks)
        return _invoke(kernel, state, dt, start, stop, frames, rng, t0, args, *constants)

    return advance


@lru_cache(maxsize=16)
def _langevin_kernel(force, inertial):
    evaluate = _compile(force)

    @njit
    def field(t, x, args):
        f = _array(evaluate(t, np.broadcast_to(x, x.shape), *args))
        if f.shape != x.shape:
            raise ValueError("force must have the same shape as x0")
        _finite(f)
        return f

    @njit(boundscheck=True, nogil=True)
    def advance(x, v, kick, z, tick, h, drift, decay, sigma, args):
        # Carry the last half kick across chunks and sampling boundaries.
        if inertial and tick == 0:
            kick[:] = drift * field(0., x, args)
        for j in range(z.shape[0]):
            noise = sigma * z[j].reshape(x.shape)
            if inertial:
                v += kick
                x += (h / 2) * v
                v *= decay
                v += noise
                x += (h / 2) * v
                kick[:] = drift * field((tick + j + 1) * h, x, args)
                v += kick
            else:
                x += _euler(field((tick + j) * h, x, args), noise, drift)

    return advance


def prepare_langevin(force, inertial, args):
    """Bind a user force for the same bounded noise chunks as the C++ solver."""
    _require_jit()
    _check_callback(force)
    kernel = _langevin_kernel(force, inertial)

    def advance(x, v, kick, z, tick, h, drift, decay, sigma):
        _invoke(kernel, x, v, kick, z, tick, h, drift, decay, sigma, args)

    return advance
