"""Coordinate maps for bounded stochastic dynamics."""
import numpy as np

from ..core import real_array

__all__ = ["periodic", "reflect"]


def _interval(x, low, high):
    a = real_array(x, "coordinates")
    lo = np.broadcast_to(real_array(low, "low"), a.shape)
    hi = np.broadcast_to(real_array(high, "high"), a.shape)
    with np.errstate(over="raise", invalid="raise"):
        width = hi - lo
        if not a.size or np.any(width <= 0):
            raise ValueError("expected nonempty coordinates and low < high")
        return a - lo, lo, hi, width


def periodic(x, low, high):
    """Wrap coordinates into [low, high). Bounds can vary along the last axis."""
    delta, lo, hi, width = _interval(x, low, high)
    wrapped = lo + np.remainder(delta, width)
    return np.where(wrapped >= hi, lo, wrapped)


def reflect(x, low, high):
    """Fold positions into [low, high], including multiple wall crossings.

    This is an endpoint map for positions. Inertial collisions additionally
    require a velocity rule.
    """
    delta, lo, hi, width = _interval(x, low, high)
    with np.errstate(over="raise", invalid="raise"):
        d = np.remainder(delta, 2 * width)
    return np.where(d <= width, lo + d, hi - (d - width))
