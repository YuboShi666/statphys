"""Phase order and plaquette winding on angular fields."""
from math import pi

import numpy as np


def phase_order(theta, *, axis=None):
    """Return the modulus of the mean unit phasor along the selected axes."""
    a = np.asarray(theta)
    if not a.size or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("expected nonempty finite real phases in radians")
    return _order(a.astype(float, copy=False), np, axis)


def _order(theta, xp, axis=None):
    return xp.hypot(xp.cos(theta).mean(axis=axis), xp.sin(theta).mean(axis=axis))


def _angles(x, shape=None):
    a = np.asarray(x, dtype=float)
    if (a.ndim != 2 or min(a.shape) < 2 or not np.isfinite(a).all()
            or (shape is not None and shape != a.shape)):
        raise ValueError("expected a finite 2D array matching the lattice")
    return a % (2*pi)


def _charge(theta, xp):
    def link(axis, shift):
        dx = xp.roll(theta, shift, axis) - theta
        return (dx + pi) % (2*pi) - pi

    x, y = link(1, -1), link(0, 1)
    return xp.rint((x + xp.roll(y, -1, 1) - xp.roll(x, 1, 0) - y)/(2*pi))


def vortex_charge(theta):
    """Counterclockwise plaquette winding with decreasing rows pointing north."""
    return _charge(_angles(theta), np).astype(np.int8)
