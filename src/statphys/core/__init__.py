"""Small shared building blocks for simulations."""
from dataclasses import dataclass
from operator import index

import numpy as np

# Compatibility for callers of the original shared module.
from ..observables import OnlineMoments as OnlineMoments
from ..random import native_seed as native_seed


@dataclass
class Trajectory:
    """Time is the first axis. Auxiliary bath force is available only for GLE."""

    t: np.ndarray
    x: np.ndarray
    v: np.ndarray | None = None
    bath: np.ndarray | None = None


def finite(x, name, *, minimum=None):
    value = float(x)
    if not np.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"invalid {name}")
    return value


def positive(x, name):
    value = finite(x, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def integer(x, name, minimum=1):
    if isinstance(x, (bool, np.bool_)) or index(x) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return index(x)


def real_array(values, name):
    """Convert finite real numerical arrays without discarding imaginary parts."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be finite and real")
    result = np.asarray(raw, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite and real")
    return result
