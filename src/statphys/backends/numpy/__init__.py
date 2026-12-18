"""Host arrays and matrix operations for NumPy and SciPy."""
import numpy as np
from scipy import sparse


def array_module():
    """Return the host array implementation."""
    return np


def matrix_kick(factor, dw):
    """Apply a validated diffusion matrix to one or more rows of Wiener increments."""
    if dw.ndim == 1:
        return factor @ dw
    if sparse.issparse(factor):
        return (factor @ dw.T).T
    if factor.ndim == 2:
        return dw @ factor.T
    return np.einsum("pij,pj->pi", factor, dw)
