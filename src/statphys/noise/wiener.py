"""Streaming Wiener increments for custom integration loops."""
import numpy as np

from ..core import positive


class Wiener:
    """Independent Gaussian increments with variance dt per coordinate.

    Each call advances a single NumPy generator. Pass a seed for replay or
    an existing Generator to share its stream. No trajectory is retained.
    """

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def increment(self, dt, shape=()):
        """Draw dW with the requested state shape, including scalar shape ()."""
        return np.sqrt(positive(dt, "dt")) * self.rng.standard_normal(shape)
