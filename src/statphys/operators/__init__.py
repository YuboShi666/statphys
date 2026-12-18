"""Composable state updates and finite-difference operators."""
import numpy as np

from ..core import positive, real_array

__all__ = ["periodic_laplacian", "compose"]


def periodic_laplacian(x, *, axis=-1, spacing=1.):
    """Second difference along a periodic axis, divided by the squared grid spacing."""
    a = real_array(x, "field")
    if not a.ndim or not a.size:
        raise ValueError("expected a nonempty array")
    h = positive(spacing, "spacing")
    out = (np.roll(a, 1, axis=axis) - a) + (np.roll(a, -1, axis=axis) - a)
    return out if h == 1. else out / h / h


def compose(*updates):
    """Chain update(t, x) callbacks from left to right at the same simulation time."""
    if not updates or not all(callable(fn) for fn in updates):
        raise ValueError("provide at least one callable update")

    def apply(t, x):
        for update in updates:
            x = update(t, x)
        return x

    return apply
