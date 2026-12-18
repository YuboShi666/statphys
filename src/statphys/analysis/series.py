"""Correlation functions, phase diagnostics and scalar time series."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from ..core import integer


def _series(values):
    if np.iscomplexobj(values):
        raise ValueError("expected a real series")
    x = np.asarray(values, float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite vector")
    return x


def autocorrelation(values, *, normalized=True):
    """Linear connected autocovariance at every lag, divided by available pairs."""
    x = _series(values)
    x = x-x.mean()
    n = next_fast_len(2*x.size-1)
    corr = irfft(abs(rfft(x, n))**2, n)[:x.size] / np.arange(x.size, 0, -1)
    if not normalized:
        return corr
    if corr[0] <= 0:
        raise ValueError("constant series has no normalized correlation")
    return corr/corr[0]


def spatial_correlation(field, *, connected=True):
    """Circular, translation-averaged correlation on a periodic lattice."""
    x = np.asarray(field, float)
    if not x.ndim or not x.size or not np.isfinite(x).all():
        raise ValueError("expected a finite lattice")
    if connected:
        x = x-x.mean()
    return np.fft.ifftn(abs(np.fft.fftn(x))**2).real / x.size


def binder_cumulant(magnetization):
    """Scalar Binder cumulant U4 using raw moments of signed magnetization."""
    m = _series(magnetization)
    scale = np.max(abs(m))
    if not scale:
        raise ValueError("second moment vanishes")
    squared = (m/scale)**2
    return float(1 - (squared @ squared)/(3*m.size*squared.mean()**2))


def crossings(grid, first, second):
    """All isolated sampled zeros and linear sign crossings, without extrapolation."""
    t, a, b = map(_series, (grid, first, second))
    if t.size < 2 or a.shape != t.shape or b.shape != t.shape or (np.diff(t) <= 0).any():
        raise ValueError("matching vectors on a strictly increasing grid required")
    y = a-b
    if np.any((y[1:] == 0) & (y[:-1] == 0)):
        raise ValueError("overlapping curves have nonisolated crossings")
    i = np.flatnonzero((np.signbit(y[:-1]) != np.signbit(y[1:]))
                       & (y[:-1] != 0) & (y[1:] != 0))
    return np.sort(np.r_[t[y == 0], t[i]-y[i]*np.diff(t)[i]/np.diff(y)[i]])


def noise_spectrum(samples, dt, *, segment=None):
    """One-sided Welch PSD per unit cyclic frequency for a real scalar record."""
    from scipy.signal import welch

    from ..core import integer, positive

    x = _series(samples)
    n = min(256, len(x)) if segment is None else integer(segment, "segment", 2)
    if n < 2 or n > len(x):
        raise ValueError("segment must contain 2 to len(samples) points")
    return welch(x, fs=1/positive(dt, "dt"), nperseg=n, scaling="density")


def structure_factor(theta, *, connected=False):
    """XY spin structure factor in unshifted FFT order, normalized by site count."""
    from scipy.fft import fftn

    from ..observables.angles import _angles

    a = _angles(theta)
    x, y = np.cos(a), np.sin(a)
    if connected:
        x, y = x-x.mean(), y-y.mean()
    return (abs(fftn(x))**2 + abs(fftn(y))**2)/a.size


def spin_correlation(theta, *, connected=False):
    """Translation-averaged spin dot product at each (row, column) displacement."""
    from scipy.fft import ifftn

    return ifftn(structure_factor(theta, connected=connected)).real


def cross_correlation(x, y, *, max_lag=None):
    """Positive lags correlate x[t] with y[t+k], using global means and RMS scales."""
    from scipy.signal import correlate

    a, b = _series(x), _series(y)
    if a.shape != b.shape:
        raise ValueError("expected equal-length series")
    n = len(a)
    stop = n if max_lag is None else integer(max_lag, "max_lag", 0)+1
    if stop > n:
        raise ValueError("max_lag must be less than record length")
    a, b = a-a.mean(), b-b.mean()
    scale = np.sqrt(np.mean(a*a)*np.mean(b*b))
    if not scale:
        raise ValueError("constant series has no normalized cross-correlation")
    return correlate(b, a, mode="full")[n-1:n-1+stop]/((n-np.arange(stop))*scale)


def time_averaged_msd(values):
    """All-lag time-averaged squared displacement of one scalar trajectory, via FFT."""
    x = _series(values)
    x = x-x.mean()
    n = len(x)
    m = next_fast_len(2*n-1)
    dots = irfft(abs(rfft(x, m))**2, m)[:n]
    squared = np.r_[0., np.cumsum(x*x)]
    totals = squared[n:0:-1] + (squared[-1]-squared[:-1]) - 2*dots
    totals[0] = 0.
    return np.maximum(totals, 0.)/np.arange(n, 0, -1)


def first_passage(values, level, *, dt, direction="above"):
    """First sampled time at or beyond a threshold, or infinity for an unobserved hit."""
    from ..core import finite, positive

    x = np.asarray(values)
    threshold = finite(level, "level")
    h = positive(dt, "dt")
    if (x.ndim not in (1, 2) or not x.size or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all() or direction not in ("above", "below")):
        raise ValueError("use finite (time,) or (time, paths) data and above or below")
    hit = x >= threshold if direction == "above" else x <= threshold
    times = np.where(hit.any(axis=0), h*hit.argmax(axis=0), np.inf)
    return float(times) if x.ndim == 1 else times


@dataclass(frozen=True)
class MeanShift:
    """Late minus early mean, with an approximate interval based on block means."""

    difference: float
    low: float
    high: float
    block_size: int
    confidence: float


class TimeSeries:
    """A finite real record sampled on a uniform grid."""

    def __init__(self, values, dt=1.):
        from ..core import positive

        self.values = _series(values).copy()
        self.dt = positive(dt, "dt")

    @property
    def t(self):
        return self.dt*np.arange(len(self.values))

    def autocorrelation(self, *, max_lag=None, normalized=True):
        """Return lags zero through max_lag, using the available pair count."""
        stop = len(self.values) if max_lag is None else integer(max_lag, "max_lag", 0)+1
        if stop > len(self.values):
            raise ValueError("max_lag must be less than record length")
        return autocorrelation(self.values, normalized=normalized)[:stop]

    def power_spectrum(self, *, segment=None):
        return noise_spectrum(self.values, self.dt, segment=segment)

    def integrated_autocorrelation_time(self):
        """Geyer initial monotone estimate in physical time. White noise gives dt/2."""
        n = len(self.values)
        if n < 4:
            raise ValueError("need at least four samples")
        # Use a common denominator for a positive semidefinite sample covariance.
        ac = self.autocorrelation()*(1.-np.arange(n)/n)
        pairs = ac[:2*(n//2)].reshape(-1, 2).sum(axis=1)
        pairs = np.minimum.accumulate(pairs)
        tau = pairs[pairs > 0].sum()-.5
        if tau <= 0:
            raise ValueError("insufficient data for a positive correlation-time estimate")
        return float(tau*self.dt)

    def effective_sample_size(self):
        """Estimated information for the mean. Anticorrelation can give ESS > n."""
        return len(self.values)*self.dt/(2*self.integrated_autocorrelation_time())

    def stationarity(self, *, blocks=16, confidence=.95):
        """Screen for a mean shift with a Welch interval across early and late blocks.

        Blocks must be long relative to the correlation time. This diagnostic
        alone cannot establish stationarity or detect all changes in variance.
        """
        from scipy.stats import t

        blocks = integer(blocks, "blocks", 4)
        if blocks % 2 or blocks > len(self.values) or not 0 < confidence < 1:
            raise ValueError("expected an even block count and confidence in (0, 1)")
        width = len(self.values)//blocks
        m = blocks//2
        # Leave the remainder at the center to retain both ends.
        early = self.values[:m*width].reshape(m, width).mean(axis=1)
        late = self.values[-m*width:].reshape(m, width).mean(axis=1)
        delta = float(late.mean()-early.mean())
        u, v = early.var(ddof=1)/m, late.var(ddof=1)/m
        radius = 0.
        if u+v > 0:
            df = (m-1)/((u/(u+v))**2+(v/(u+v))**2)
            radius = float(t.ppf((1+confidence)/2, df)*np.sqrt(u+v))
        return MeanShift(delta, delta-radius, delta+radius, width, confidence)

    def plot(self, *, ylabel="Signal"):
        """Return an editable Matplotlib figure."""
        import matplotlib.pyplot as plt

        from ..visualization import paper_style, style_axes

        with paper_style():
            fig, ax = plt.subplots(figsize=(6., 3.), layout="constrained")
            ax.plot(self.t, self.values)
            ax.set(xlabel="Time $t$", ylabel=ylabel)
            style_axes(ax)
            return fig
