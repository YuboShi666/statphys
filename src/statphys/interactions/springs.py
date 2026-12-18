"""Sparse and periodic spring interactions."""
import numpy as np
from scipy import sparse

from ..core import finite, real_array
from ..operators import periodic_laplacian


class SpringNetwork:
    """Diffusive springs with optional on-site pinning.

    Pass a SciPy sparse matrix W. Row i defines the force on site i as
    sum_j W[i,j] (x[j] - x[i]) - pinning*x[i]. Directed weights are allowed.
    Each site can have one or more independent Cartesian components.
    """

    def __init__(self, weights, *, pinning=0.):
        if not sparse.issparse(weights) or weights.ndim != 2:
            raise TypeError("weights must be a SciPy sparse matrix or sparse array")
        if not weights.shape[0] or weights.shape[0] != weights.shape[1]:
            raise ValueError("weights must be nonempty and square")
        if weights.dtype.kind not in "fiu":
            raise TypeError("weights must be real")
        w = weights.astype(float, copy=True).tocsr()
        w.check_format(full_check=True)
        w.sum_duplicates()
        self._data = np.ascontiguousarray(real_array(w.data, "weights")) if w.nnz else np.empty(0)
        self._indices = np.ascontiguousarray(w.indices, dtype=np.int64)
        self._offsets = np.ascontiguousarray(w.indptr, dtype=np.int64)
        self._matrix = w
        self._degree = np.asarray(w.sum(axis=1)).ravel()
        self.spring = 0.
        self.pinning = finite(pinning, "pinning", minimum=0.)

    @classmethod
    def ring(cls, coupling=1., *, pinning=0.):
        """Construct a periodic scalar chain without storing a graph."""
        obj = cls.__new__(cls)
        obj._data = np.empty(0)
        obj._indices = obj._offsets = np.empty(0, dtype=np.int64)
        obj._matrix = None
        obj.spring = finite(coupling, "coupling")
        obj.pinning = finite(pinning, "pinning", minimum=0.)
        return obj

    def _check(self, x):
        if self._matrix is None:
            if x.ndim != 1 or x.size < 3:
                raise ValueError("a ring needs at least three scalar sites")
        elif x.ndim not in (1, 2) or x.shape[0] != self._matrix.shape[0]:
            raise ValueError("expected one row per site, shape (N,) or (N, d)")

    def __call__(self, t, x):
        """Evaluate the force with NumPy and SciPy at positions x."""
        self._check(x)
        if self._matrix is None:
            return self.spring*periodic_laplacian(x)-self.pinning*x
        degree = self._degree if x.ndim == 1 else self._degree[:, None]
        return self._matrix @ x - (degree+self.pinning)*x
