"""Classical noise on uniform time grids, with time and path as the first two axes."""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

from ..backends.cpp import kernels
from ..core import Trajectory, finite, integer, positive
from ..random import native_seed
from .gaussian import GaussianNoise, correlated_noise, gaussian_noise
from .wiener import Wiener


def telegraph_noise(samples, *, dt, rate, amplitude=1., paths=1, seed=None):
    """Symmetric stationary telegraph noise on an exact observation grid."""
    n, p = integer(samples, "samples"), integer(paths, "paths")
    h, r = positive(dt, "dt"), positive(rate, "rate")
    a = finite(amplitude, "amplitude", minimum=0)
    rng = np.random.default_rng(seed)
    flips = -.5*np.expm1(-2*r*h)
    out = np.empty((n, p))
    out[0] = rng.choice([-a, a], size=p)
    out[1:] = np.where(rng.random((n-1, p)) < flips, -1., 1.)
    return np.cumprod(out, axis=0, out=out)


def powerlaw_noise(samples, *, dt, exponent=1., low=None, high=None,
                   std=1., paths=1, seed=None):
    """Periodic Gaussian noise with band-limited PSD proportional to f**(-exponent).

    DC is excluded. The normalization specifies ensemble RMS without rescaling
    individual realizations, preserving the Gaussian law.
    """
    n, p = integer(samples, "samples", 2), integer(paths, "paths")
    h, alpha = positive(dt, "dt"), finite(exponent, "exponent")
    std = finite(std, "std", minimum=0)
    lo = 0. if low is None else finite(low, "low", minimum=0)
    hi = .5/h if high is None else positive(high, "high")
    if not lo <= hi <= .5/h:
        raise ValueError("require 0 <= low <= high <= Nyquist frequency")
    f = rfftfreq(n, h)
    use = (f > 0) & (f >= lo) & (f <= hi)
    if not use.any():
        raise ValueError("no positive Fourier bins inside the requested band")
    log_weights = -.5*alpha*np.log(f[use])
    w = np.zeros_like(f)
    w[use] = np.exp(log_weights-log_weights.max())
    # Interior rFFT bins occur in conjugate pairs. Nyquist occurs once.
    norm = 2*(w @ w) - (w[-1]**2 if n % 2 == 0 else 0.)
    w *= std*np.sqrt(n/norm)
    white = np.random.default_rng(seed).standard_normal((n, p))
    return irfft(rfft(white, axis=0)*w[:, None], n=n, axis=0)


def fractional_gaussian_noise(samples, *, hurst, dt=1., paths=1, seed=None):
    """Davies–Harte type circulant embedding with reflected midpoint covariance."""
    n, p = integer(samples, "samples"), integer(paths, "paths")
    h, H = positive(dt, "dt"), positive(hurst, "hurst")
    if H >= 1:
        raise ValueError("hurst must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    if H == .5:
        return rng.standard_normal((n, p))*np.sqrt(h)
    size = next_fast_len(n)
    k = np.arange(1, size+1, dtype=float)
    # Avoid subtracting three nearly equal powers at large lags.
    ac = np.empty(size+1)
    ac[0], ac[1] = 1., np.expm1((2*H-1)*np.log(2.))
    u = 1/k[1:]
    ac[2:] = .5*k[1:]**(2*H)*(np.expm1(2*H*np.log1p(u)) +
                               np.expm1(2*H*np.log1p(-u)))
    spectrum = rfft(np.r_[ac, ac[-2:0:-1]]).real
    if spectrum.min() < -1e-11*max(1., spectrum.max()):
        raise ArithmeticError("circulant embedding has a negative eigenvalue")
    white = rng.standard_normal((2*size, p))
    result = irfft(rfft(white, axis=0)*np.sqrt(spectrum.clip(0))[:, None], axis=0)
    return result[:n]*h**H


def fractional_brownian(steps, *, hurst, dt=1., paths=1, seed=None):
    """Fractional Brownian paths from zero with variance t**(2H)."""

    increments = fractional_gaussian_noise(steps, hurst=hurst, dt=dt, paths=paths, seed=seed)
    x = np.empty((len(increments)+1, increments.shape[1]))
    x[0] = 0.
    np.cumsum(increments, axis=0, out=x[1:])
    return Trajectory(np.arange(len(x))*dt, x)


def levy_flight(steps, *, alpha, dt=1., scale=1., paths=1, seed=None):
    """Symmetric stable motion with increment CF exp(-dt*|scale*k|**alpha)."""
    from scipy.stats import levy_stable


    n, p = integer(steps, "steps"), integer(paths, "paths")
    h, a = positive(dt, "dt"), positive(alpha, "alpha")
    if a > 2:
        raise ValueError("alpha must lie in (0, 2]")
    size = positive(scale, "scale")*h**(1/a)
    z = levy_stable.rvs(a, 0, scale=size, size=(n, p), random_state=np.random.default_rng(seed))
    x = np.zeros((n+1, p))
    np.cumsum(z, axis=0, out=x[1:])
    if not np.isfinite(x).all():
        raise FloatingPointError("stable increments exceed floating point range")
    return Trajectory(h*np.arange(n+1), x)


def fluctuator_bath(samples, *, dt, rates, amplitudes, paths=1, seed=None):
    """Sum independent symmetric two-state fluctuators on a common grid."""
    rates, amplitudes = np.asarray(rates), np.asarray(amplitudes)
    if rates.ndim != 1 or not rates.size or amplitudes.shape != rates.shape:
        raise ValueError("supply paired rates and amplitudes")
    rng = np.random.default_rng(seed)
    total = np.zeros((integer(samples, "samples"), integer(paths, "paths")))
    for rate, amplitude in zip(rates, amplitudes):
        total += telegraph_noise(samples, dt=dt, rate=rate, amplitude=amplitude,
                                 paths=paths, seed=rng)
    return total


def white_noise(samples, *, dt, std=1., mean=0., paths=1, seed=None):
    """Independent Gaussian values with per-sample standard deviation std."""
    n, p = integer(samples, "samples"), integer(paths, "paths")
    positive(dt, "dt")
    return np.random.default_rng(seed).normal(finite(mean, "mean"),
                                               finite(std, "std", minimum=0), (n, p))


def ou_noise(samples, *, dt, rate, std=1., mean=0., paths=1, seed=None):
    """Stationary Gaussian noise with covariance std**2 * exp(-rate*abs(lag))."""
    from scipy.signal import lfilter

    n, p = integer(samples, "samples"), integer(paths, "paths")
    decay = positive(dt, "dt")*positive(rate, "rate")
    sigma = finite(std, "std", minimum=0)
    z = np.random.default_rng(seed).standard_normal((p, n))
    z[:, 0] *= sigma
    z[:, 1:] *= sigma*np.sqrt(-np.expm1(-2*decay))
    return lfilter([1.], [1., -np.exp(-decay)], z, axis=-1).T + finite(mean, "mean")


def poisson_noise(samples, *, dt, rate, paths=1, seed=None):
    """Independent event counts per bin of width dt, including the first bin."""
    n, p = integer(samples, "samples"), integer(paths, "paths")
    intensity = positive(dt, "dt")*finite(rate, "rate", minimum=0)
    return np.random.default_rng(seed).poisson(intensity, size=(n, p))


def shot_noise(samples, *, dt, rate, decay, amplitude=1., initial=0., paths=1,
               seed=None, max_events=10_000_000):
    """Poisson pulses with exponential decay, starting at a specified value at t=0."""

    x = kernels().poisson_grid(False, integer(samples, "samples")-1, integer(paths, "paths"),
                             positive(dt, "dt"), finite(rate, "rate", minimum=0),
                             finite(amplitude, "amplitude"), positive(decay, "decay"),
                             finite(initial, "initial"), integer(max_events, "max_events"),
                             native_seed(seed))
    if not np.isfinite(x).all():
        raise FloatingPointError("shot record exceeds floating point range")
    return x


_GENERATORS = {
    "white": white_noise, "ou": ou_noise, "telegraph": telegraph_noise,
    "powerlaw": powerlaw_noise, "fractional": fractional_gaussian_noise,
    "fluctuators": fluctuator_bath, "poisson": poisson_noise, "shot": shot_noise,
    "correlated": correlated_noise, "covariance": gaussian_noise, "psd": gaussian_noise,
}


def generate(kind, *, samples, dt, paths=1, seed=None, **parameters):
    """Select a noise model. Parameters and units follow the individual generator."""
    if kind not in _GENERATORS:
        raise ValueError(f"choose a noise model from {tuple(_GENERATORS)}")
    if kind in ("covariance", "psd") and parameters.get(kind) is None:
        raise ValueError(f"supply {kind} as an array or callable")
    return _GENERATORS[kind](samples, dt=dt, paths=paths, seed=seed, **parameters)


__all__ = [
    "Wiener", "generate", "white_noise", "ou_noise", "poisson_noise", "shot_noise",
    "GaussianNoise", "gaussian_noise", "correlated_noise", "telegraph_noise",
    "powerlaw_noise", "fluctuator_bath", "fractional_gaussian_noise",
    "fractional_brownian", "levy_flight",
]
