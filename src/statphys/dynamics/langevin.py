"""Fixed-step real Langevin trajectories with independent Wiener components."""
from math import cos, exp, expm1, isfinite, sin, sqrt
from operator import index

import numpy as np

from ..backends.cpp import kernels
from ..core import Trajectory
from ..integrators._increments import euler, heun


def _positive(value, name, *, zero=False):
    value = float(value)
    if not isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return value


def _thermal(temperature, k_b):
    return _positive(temperature, "temperature", zero=True) * _positive(k_b, "k_b")


def _array(value, shape):
    a = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite nonempty state or coefficient")
    return a


def _start(x0, dt, steps, seed, stride):
    h = _positive(dt, "dt")
    n = index(steps)
    stride = index(stride)
    if n < 1 or stride < 1 or n % stride:
        raise ValueError("stride must divide positive steps")
    shape = np.shape(x0)
    x = np.empty((n//stride + 1,) + shape)
    x[0] = _array(x0, shape)
    return Trajectory(np.arange(0, n + 1, stride) * h, x), h, np.random.default_rng(seed)


def _coeff(fn, t, x):
    return _array(fn(t, x), np.shape(x))


def _check(*values):
    if not all(np.isfinite(a).all() for a in values):
        raise FloatingPointError("nonfinite trajectory; check coefficients and dt")


def solve_langevin(drift, diffusion, x0, *, dt, steps, interpretation="ito", seed=None, stride=1):
    """Solve dx = a(t,x) dt + b(t,x) dW with diagonal noise amplitudes."""
    if interpretation not in ("ito", "stratonovich"):
        raise ValueError("interpretation must be 'ito' or 'stratonovich'")
    out, h, rng = _start(x0, dt, steps, seed, stride)
    x = out.x[0]
    for i in range(steps):
        t = i*h
        dw = sqrt(h) * rng.standard_normal(np.shape(x))
        dx = euler(_coeff(drift, t, x), dw * _coeff(diffusion, t, x), h)
        if interpretation == "stratonovich":
            # Stochastic Heun must reuse the predictor's Wiener increment.
            y, end = x + dx, (i+1)*h
            dx = heun(dx, _coeff(drift, end, y), dw * _coeff(diffusion, end, y), h)
        x = x + dx
        _check(x)
        if (i+1) % stride == 0:
            out.x[(i+1)//stride] = x
    return out


def overdamped(force, x0, *, dt, steps, temperature=1., gamma=1., k_b=1., seed=None, stride=1):
    """Constant friction gamma, mobility 1/gamma. Euler-Maruyama."""
    friction = _positive(gamma, "gamma")
    sigma = sqrt(2 * _thermal(temperature, k_b) / friction)
    return solve_langevin(lambda t, x: _coeff(force, t, x) / friction,
                    lambda t, x: sigma, x0, dt=dt, steps=steps, seed=seed, stride=stride)


def ornstein_uhlenbeck(x0, *, dt, steps, rate=1., mean=0., diffusion=1., seed=None, stride=1):
    """Exact OU transition for drift rate*(mean-x) and amplitude sqrt(2D)."""
    out, h, rng = _start(x0, dt, steps, seed, stride)
    r = _positive(rate, "rate")
    d = _positive(diffusion, "diffusion", zero=True)
    center = _array(mean, np.shape(x0))
    scale = sqrt(d * (-expm1(-2 * r * h) / r))
    x = out.x[0]
    for i in range(steps):
        x = x + (-expm1(-r*h)) * (center-x) + scale*rng.standard_normal(center.shape)
        _check(x)
        if (i+1) % stride == 0:
            out.x[(i+1)//stride] = x
    return out


def underdamped(force, x0, v0=0., *, dt, steps, mass=1., temperature=1.,
                gamma=1., k_b=1., seed=None, stride=1):
    """BAOAB integrator with drag force -gamma*v."""
    return _inertial(force, x0, v0, dt, steps, mass, temperature, gamma, k_b,
                     seed, None, None, stride)


def generalized(force, x0, v0=0., *, tau, dt, steps, mass=1., temperature=1.,
                gamma=1., k_b=1., bath0=None, seed=None, stride=1):
    """Exponential memory kernel gamma/tau * exp(-t/tau), thermal bath by default."""
    return _inertial(force, x0, v0, dt, steps, mass, temperature, gamma, k_b,
                     seed, _positive(tau, "tau"), bath0, stride)


def _inertial(force, x0, v0, dt, steps, mass, temperature, gamma, k_b, seed, tau, bath0, stride):
    out, h, rng = _start(x0, dt, steps, seed, stride)
    m = _positive(mass, "mass")
    g = _positive(gamma, "gamma", zero=tau is None)
    kt = _thermal(temperature, k_b)
    shape = np.shape(x0)
    out.v = np.empty_like(out.x)
    out.v[0] = _array(v0, shape)
    if tau is None:
        decay, variance = g*h/m, kt/m
    else:
        decay, variance = h/tau, kt*g/tau
        out.bath = np.empty_like(out.x)
        if bath0 is None:
            bath0 = sqrt(variance) * rng.standard_normal(shape)
        out.bath[0] = _array(bath0, shape)
        # Exact reversible half-step for m dv/dt = z, dz/dt = -gamma*v/tau.
        omega = sqrt(g/(m*tau))
        c, s = cos(omega*h/2), sin(omega*h/2)
        impedance = m*omega

        def rotate(v, z):
            return c*v + s*z/impedance, c*z - s*impedance*v

    damp = exp(-decay)
    sigma = sqrt(variance * -expm1(-2*decay))
    x, v = out.x[0], out.v[0]
    if tau is not None:
        z = out.bath[0]
    kick = h/(2*m) * _coeff(force, 0., x)
    for i in range(steps):
        v = v + kick
        x = x + h/2*v
        noise = sigma * rng.standard_normal(shape)
        if tau is None:
            v = damp*v + noise
        else:
            v, z = rotate(v, z)
            v, z = rotate(v, damp*z + noise)
            _check(z)
        x = x + h/2*v
        kick = h/(2*m) * _coeff(force, (i+1)*h, x)
        v = v + kick
        _check(x, v)
        if (i+1) % stride == 0:
            frame = (i+1)//stride
            out.x[frame], out.v[frame] = x, v
            if tau is not None:
                out.bath[frame] = z
    return out


def fast_langevin(model, x0, *, dt, steps, stride=1, workers=1, seed=None, **options):
    """C++ independent paths. See docs/langevin.md for model-specific options.

    Mechanical force is bias + linear*x + cubic*x**3. OU uses rate, mean,
    diffusion. Geometric noise uses drift and volatility.
    """

    models = ("overdamped", "underdamped", "generalized", "ou", "ito", "stratonovich")
    if model not in models:
        raise ValueError(f"choose a model from {models}")
    h = _positive(dt, "dt")
    steps, stride, workers = map(index, (steps, stride, workers))
    if steps < 1 or stride < 1 or steps % stride or not 1 <= workers <= 256:
        raise ValueError("stride must divide positive steps; workers must be in [1,256]")
    frames = steps // stride + 1
    shape = np.shape(x0)
    x = _array(x0, shape)
    v = z = np.zeros_like(x)
    thermal = False
    drift = damp = bias = linear = cubic = c = s1 = s2 = bath_std = 0.
    if model == "ou":
        rate = _positive(options.pop("rate", 1.), "rate")
        d = _positive(options.pop("diffusion", 1.), "diffusion", zero=True)
        bias = float(options.pop("mean", 0.))
        drift = -expm1(-rate*h)
        noise = sqrt(d * (-expm1(-2*rate*h) / rate))
    elif model in ("ito", "stratonovich"):
        linear = float(options.pop("drift", 0.))
        noise = float(options.pop("volatility", 1.)) * sqrt(h)
    else:
        kt = _thermal(options.pop("temperature", 1.), options.pop("k_b", 1.))
        g = _positive(options.pop("gamma", 1.), "gamma", zero=model == "underdamped")
        bias = float(options.pop("bias", 0.))
        linear = float(options.pop("linear", 0.))
        cubic = float(options.pop("cubic", 0.))
        if model == "overdamped":
            drift = h/g
            noise = sqrt(2*kt*drift)
        else:
            v = _array(options.pop("v0", 0.), shape)
            m = _positive(options.pop("mass", 1.), "mass")
            drift = h/(2*m)
            if model == "underdamped":
                decay, variance = g*h/m, kt/m
            else:
                if "tau" not in options:
                    raise ValueError("generalized requires tau")
                tau = _positive(options.pop("tau"), "tau")
                decay, variance = h/tau, kt*g/tau
                bath_std = sqrt(variance)
                bath0 = options.pop("bath0", None)
                thermal = bath0 is None
                if not thermal:
                    z = _array(bath0, shape)
                omega = sqrt(g/(m*tau))
                c, s = cos(omega*h/2), sin(omega*h/2)
                s1, s2 = s/(m*omega), s*m*omega
            damp = exp(-decay)
            noise = sqrt(variance * -expm1(-2*decay))
    if options:
        raise TypeError(f"unused options for {model}: {sorted(options)}")
    coeff = np.array([h, drift, damp, noise, bias, linear, cubic, c, s1, s2, bath_std])
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite coefficients")
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    seed = index(seed)
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    arrays = kernels().simulate(models.index(model), coeff, x, v, z, thermal,
                              frames, stride, seed, workers)

    def time_first(a):
        if a.size:
            return np.moveaxis(a.reshape(shape + (frames,)), -1, 0)
        return None

    return Trajectory(np.arange(frames) * (stride*h), *map(time_first, arrays))
