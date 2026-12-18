"""Generalized Langevin equations with a causal scalar memory kernel."""
import numpy as np
from scipy.fft import irfft, rfft
from scipy.special import gamma as gamma_function

from ..core import Trajectory, finite, integer, positive
from ..noise.gaussian import GaussianNoise, _real
from ..random import native_seed
from ..sde import linear
from ..sde.ensemble import _grid


def _thermal(mass, temperature, k_b):
    kt = positive(k_b, "k_b")*finite(temperature, "temperature", minimum=0.)
    return positive(mass, "mass"), finite(kt, "thermal energy")


def _paths(x, paths, name):
    return np.broadcast_to(_real(x, name), (paths,)).copy()


def _modes(gamma, tau):
    g, t = (np.atleast_1d(_real(v, k)) for v, k in ((gamma, "gamma"), (tau, "tau")))
    if (g.ndim != 1 or not len(g) or g.shape != t.shape or
            (g <= 0).any() or (t <= 0).any()):
        raise ValueError("gamma and tau must be matching positive vectors")
    return g/t, t


def prony_kernel(lag, *, gamma, tau):
    """Evaluate sum_i gamma_i/tau_i exp(-lag/tau_i) at nonnegative lags."""
    weights, times = _modes(gamma, tau)
    t = _real(lag, "lag")
    if (t < 0).any():
        raise ValueError("expected nonnegative lags")
    return np.exp(-t[..., None]/times) @ weights


def prony(x0, v0=0., *, gamma, tau, dt, steps, paths=1, stride=1, stiffness=0.,
          bias=0., mass=1., temperature=1., k_b=1., bath0=None, seed=None,
          workers=1, store=True):
    """Exact grid observations of a free or harmonically bound Prony GLE.

    The force is bias-stiffness*x. Each bath mode starts in thermal equilibrium
    unless bath0 is supplied. Online statistics use state order (x, v, z1, ...).
    """
    h, n, p, s = _grid(dt, steps, paths, stride)
    mass, kt = _thermal(mass, temperature, k_b)
    weights, times = _modes(gamma, tau)
    modes = len(weights)
    a = np.zeros((modes+2, modes+2))
    a[0, 1] = 1.
    a[1, 0] = -finite(stiffness, "stiffness", minimum=0.)/mass
    a[1, 2:] = 1./mass
    a[2:, 1] = -weights
    a[2:, 2:] = np.diag(-1./times)
    b = np.zeros((modes+2, modes))
    b[2:] = np.diag(np.sqrt(2*kt*weights/times))
    c = np.zeros(modes+2)
    c[1] = finite(bias, "bias")/mass
    rng = np.random.default_rng(seed)
    key = native_seed(rng)
    state = np.empty((p, modes+2))
    state[:, 0] = _paths(x0, p, "x0")
    state[:, 1] = _paths(v0, p, "v0")
    if bath0 is None:
        state[:, 2:] = rng.normal(scale=np.sqrt(kt*weights), size=(p, modes))
    else:
        state[:, 2:] = _real(bath0, "bath0")
    out = linear(a, b, state, bias=c, dt=h, steps=n, paths=p, stride=s,
                 workers=workers, store=store, seed=key)
    if not store:
        return out
    return Trajectory(out.t, out.x[..., 0], out.x[..., 1], out.x[..., 2:])


def fractional_kernel(steps, *, dt, alpha, gamma=1.):
    """Cell-averaged power-law kernel gamma*t**(-alpha)/Gamma(1-alpha).

    Both time arguments are averaged over their grid cells. The finite
    zero-lag value accounts for the integrable singularity at the origin.
    """
    n, h = integer(steps, "steps"), positive(dt, "dt")
    a = positive(alpha, "alpha")
    if a >= 1:
        raise ValueError("alpha must lie in (0, 1)")
    factor = positive(gamma, "gamma")*h**(-a)/gamma_function(3-a)
    values = np.empty(n)
    values[0] = 2.
    if n > 1:
        values[1] = 2*np.expm1((1-a)*np.log(2.))
    # Second difference of k**(2-alpha), avoiding cancellation near alpha=1.
    k = np.arange(2, n, dtype=float)
    u = 1./k
    values[2:] = k**(2-a)*((1+u)*np.expm1((1-a)*np.log1p(u)) +
                            (1-u)*np.expm1((1-a)*np.log1p(-u)))
    return _real(factor*values, "fractional kernel")


def solve(force, x0, v0=0., *, kernel, dt, steps, paths=1, stride=1, mass=1.,
          temperature=1., k_b=1., random_force=None, seed=None, method="auto"):
    """Causal midpoint GLE using tabulated or callable stationary memory.

    force(x,t) is evaluated at a predicted midpoint. Supply one kernel value
    per nonnegative lag, starting at zero. Thermal force covariance is kBT*K.
    Explicit random_force gives physical force samples of shape (steps,paths)
    and replaces the thermal drive. No motion before time zero is assumed.
    """
    h, n, p, s = _grid(dt, steps, paths, stride)
    mass, kt = _thermal(mass, temperature, k_b)
    if method not in ("auto", "direct", "fft"):
        raise ValueError("choose auto, direct or fft")
    x, v = _paths(x0, p, "x0"), _paths(v0, p, "v0")
    k = _real(kernel(h*np.arange(n)) if callable(kernel) else kernel, "kernel")
    if k.shape != (n,) or k[0] < 0:
        raise ValueError("expected steps kernel values with finite nonnegative K(0)")
    if random_force is not None:
        if seed is not None:
            raise ValueError("supply either a random_force record or a seed")
        eta = _real(random_force, "random_force")
        if eta.shape != (n, p):
            raise ValueError("expected random_force of shape (steps, paths)")
        drive = h*eta
    elif kt == 0:
        drive = np.zeros((n, p))
    else:
        def covariance(lags):
            # Preserve the ability to extend the embedding of a callable kernel.
            values = k if lags[0] == 0 else _real(kernel(lags), "kernel")
            return kt*values

        law = covariance if callable(kernel) else kt*k
        drive = GaussianNoise(n, dt=h, covariance=law).sample(p, seed=seed)
        drive *= h

    # Drive stores impulses. A half cell at lag zero acts on the unknown
    # midpoint velocity. All older cells use completed midpoint velocities.
    weights = h*h*k
    half = .5*weights[0]
    denominator = positive(mass+.5*half, "effective mass")
    history = np.empty((n, p))
    positions = np.empty((1+n//s, p))
    velocities = np.empty_like(positions)
    positions[0], velocities[0] = x, v
    spectra = {}

    def advance(lo, hi):
        nonlocal x, v
        if hi-lo <= leaf:
            for i in range(lo, hi):
                mid = x+(.5*h)*v
                f = force(mid, (i+.5)*h) if callable(force) else force
                impulse = drive[i]+h*np.broadcast_to(_real(f, "force"), (p,))
                if i > lo:
                    # Reduce contiguous path rows. A strided vector-matrix
                    # product can traverse long histories one column at a time.
                    impulse -= np.einsum("i,ij->j", weights[1:i-lo+1][::-1], history[lo:i])
                dv = (impulse-half*v)/denominator
                history[i] = v+.5*dv
                x = x+h*history[i]
                v = v+dv
                if (i+1) % s == 0:
                    positions[(i+1)//s], velocities[(i+1)//s] = x, v
            return
        # Compute the left half first. In a circular convolution of length
        # hi-lo all wraparound falls in the discarded left half.
        mid = (lo+hi)//2
        advance(lo, mid)
        length = hi-lo
        if length not in spectra:
            spectra[length] = rfft(weights[:length])[:, None]
        block = max(1, 2**19//length)
        for j in range(0, p, block):
            columns = slice(j, j+block)
            spectrum = rfft(history[lo:mid, columns], n=length, axis=0)
            spectrum *= spectra[length]
            drive[mid:hi, columns] -= irfft(spectrum, n=length, axis=0)[mid-lo:]
        advance(mid, hi)

    leaf = n if method == "direct" or (method == "auto" and n <= 512) else 64
    advance(0, n)
    if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        raise FloatingPointError("nonfinite GLE state, check the force and time step")
    return Trajectory(np.arange(len(positions))*(s*h), positions, velocities)


def fractional(force, x0, v0=0., *, alpha, gamma=1., dt, steps, **options):
    """Fractional Langevin motion with a cell-averaged power-law memory kernel."""
    kernel = fractional_kernel(steps, dt=dt, alpha=alpha, gamma=gamma)
    return solve(force, x0, v0, kernel=kernel, dt=dt, steps=steps, **options)


__all__ = ["solve", "fractional", "fractional_kernel", "prony", "prony_kernel"]
