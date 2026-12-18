"""Force and torque components for user-defined many-body equations."""
import numpy as np

from ..core import finite, real_array
from .springs import SpringNetwork

__all__ = ["SpringNetwork", "phase_ring"]


def phase_ring(theta, *, left=1., right=1., axis=-1):
    """Sum sinusoidal torques from the previous and next sites of a periodic chain.

    Angles are in radians. Unequal weights give a nonreciprocal interaction.
    The site axis is independent of any leading replica axes.
    """
    x = real_array(theta, "theta")
    if not x.ndim or not x.size:
        raise ValueError("expected a nonempty array of angles")
    return (finite(left, "left") * np.sin(np.roll(x, 1, axis=axis) - x)
            + finite(right, "right") * np.sin(np.roll(x, -1, axis=axis) - x))
