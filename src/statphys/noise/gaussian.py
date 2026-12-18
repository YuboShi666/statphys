"""Finite Gaussian records from lag covariances or one-sided discrete spectra."""
import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.linalg import eigh, toeplitz

from ..core import finite, integer, positive, real_array as _real

_MAX_DENSE = 1024


def _evaluate(source, grid, name):
    values = _real(source(grid) if callable(source) else source, name)
    if values.ndim == 0 and callable(source):
        values = np.full(grid.shape, values.item())
    if values.shape != grid.shape:
        raise ValueError(f"{name} must supply {len(grid)} samples")
    return values


def _matrix_root(matrix, *, symmetric=False):
    """Symmetric positive semidefinite covariance, including singular laws."""
    if matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("expected a nonempty square covariance")
    tol = 32*np.finfo(float).eps*len(matrix)*np.max(np.abs(matrix))
    if not np.allclose(matrix, matrix.T, atol=tol, rtol=0):
        raise ValueError("covariance must be symmetric")
    values, basis = eigh(.5*matrix+.5*matrix.T)
    if values[0] < -tol:
        raise ValueError("covariance must be positive semidefinite")
    factor = basis*np.sqrt(values.clip(0))
    return factor @ basis.T if symmetric else factor


def _embedding(c):
    # Reflect all positive lags except the midpoint. The leading n by n
    # principal submatrix of this circulant has entries C[abs(i-j)].
    row = np.concatenate((c, c[-2:0:-1]))
    spectrum = rfft(row).real
    if not np.isfinite(spectrum).all():
        raise ValueError("covariance spectrum is outside floating-point range")
    tol = 64*np.finfo(float).eps*max(1., np.log2(len(row)))*np.max(abs(spectrum))
    if spectrum.min() < -tol:
        return None
    return np.sqrt(spectrum.clip(0))


class GaussianNoise:
    """Reusable sampler for a real stationary Gaussian series on a finite grid.

    Provide one of covariance (lags 0 through samples-1) or psd (one-sided
    density at scipy.fft.rfftfreq bins, including DC). Both accept arrays
    or vectorized callables of physical lag or cyclic frequency respectively.
    """

    def __init__(self, samples, *, dt, covariance=None, psd=None, method="auto"):
        self.samples = n = integer(samples, "samples")
        self.dt = h = positive(dt, "dt")
        if (covariance is None) == (psd is None):
            raise ValueError("supply exactly one of covariance and psd")
        if method not in ("auto", "fft", "dense"):
            raise ValueError("method must be auto, fft or dense")
        if psd is not None:
            if method == "dense":
                raise ValueError("a discrete spectrum uses the periodic FFT method")
            density = _evaluate(psd, rfftfreq(n, h), "psd")
            if (density < 0).any():
                raise ValueError("spectral density must be nonnegative")
            # E[P_k] = dt * multiplicity_k * E[|X_k|^2] / n.
            mult = np.full(len(density), 2.)
            mult[0] = 1.
            if n % 2 == 0:
                mult[-1] = 1.
            self._factor = np.sqrt(density/mult)/np.sqrt(h)
            if not np.isfinite(self._factor).all():
                raise ValueError("spectral amplitude exceeds floating-point range")
            self.method, self._length = "periodic", n
            return

        c = _evaluate(covariance, h*np.arange(n), "covariance")
        if c[0] < 0 or np.max(abs(c)) > c[0]*(1+1e-14):
            raise ValueError("covariance must satisfy abs(C(t)) <= C(0)")
        if method != "dense":
            factor = _embedding(c)
            # A valid Toeplitz covariance can have an indefinite first embedding.
            # Extend only when a callable specifies the missing lags.
            if callable(covariance) and factor is None:
                for _ in range(3):
                    tail = _evaluate(covariance, h*np.arange(len(c), 2*len(c)-1), "covariance")
                    c = np.concatenate((c, tail))
                    factor = _embedding(c)
                    if factor is not None:
                        break
            if factor is not None:
                self.method, self._factor = "embedding", factor
                self._length = max(1, 2*(len(c)-1))
                return
            if method == "fft":
                raise ValueError("no positive semidefinite circulant embedding found")
        if n > _MAX_DENSE:
            raise ValueError("dense factorization limited to 1024 samples, try an extendable covariance")
        self.method, self._length = "dense", n
        self._factor = _matrix_root(toeplitz(c[:n]))

    def sample(self, paths=1, *, seed=None, mean=0., batch_size=None):
        """Draw (time, path) samples. Batches limit scratch space, preserving stream order."""
        p = integer(paths, "paths")
        center = finite(mean, "mean")
        if batch_size is None:
            batch_size = max(1, 2**20//self._length)
        batch_size = integer(batch_size, "batch_size")
        rng = np.random.default_rng(seed)
        out = np.empty((self.samples, p))
        for i in range(0, p, batch_size):
            size = min(batch_size, p-i)
            z = rng.standard_normal((size, self._length))
            if self.method == "dense":
                block = z @ self._factor.T
            else:
                spectrum = rfft(z, axis=-1)
                spectrum *= self._factor
                block = irfft(spectrum, n=self._length, axis=-1)
            out[:, i:i+size] = block[:, :self.samples].T + center
        return out


def gaussian_noise(samples, *, dt, covariance=None, psd=None, method="auto",
                   paths=1, mean=0., seed=None, batch_size=None):
    """Generate a record in one call. Reuse GaussianNoise for repeated draws."""
    generator = GaussianNoise(samples, dt=dt, covariance=covariance, psd=psd, method=method)
    return generator.sample(paths, seed=seed, mean=mean, batch_size=batch_size)


def correlated_noise(samples, *, dt, covariance, paths=1, mean=0., seed=None):
    """Independent time samples with a channel covariance. Shape (time, path, channel)."""
    n, p = integer(samples, "samples"), integer(paths, "paths")
    positive(dt, "dt")
    factor = _matrix_root(_real(covariance, "covariance"))
    mu = np.broadcast_to(_real(mean, "mean"), (len(factor),))
    z = np.random.default_rng(seed).standard_normal((n, p, len(factor)))
    return z @ factor.T + mu
