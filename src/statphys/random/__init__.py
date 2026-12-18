"""Reproducible seed management for native kernels and independent replicas."""
from operator import index

import numpy as np

__all__ = ["native_seed", "spawn_seeds", "streams"]


def native_seed(seed):
    """Derive one 64-bit native seed, consuming one draw from a supplied generator."""
    return int(np.random.default_rng(seed).integers(2**64, dtype=np.uint64))


def spawn_seeds(count, *, seed=None):
    """Return independent uint64 child seeds in the same order used by parameter_scan."""
    if isinstance(count, (bool, np.bool_)) or index(count) < 1:
        raise ValueError("count must be a positive integer")
    children = np.random.SeedSequence(seed).spawn(index(count))
    return tuple(int(child.generate_state(1, dtype=np.uint64)[0]) for child in children)


def streams(count, *, seed=None):
    """Return independent NumPy generators indexed in the same order as a scan."""
    return tuple(np.random.default_rng(s) for s in spawn_seeds(count, seed=seed))
