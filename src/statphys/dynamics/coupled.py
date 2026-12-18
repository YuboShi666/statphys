"""Streaming Langevin integration for a single system of coupled coordinates."""
from dataclasses import dataclass
from math import exp, expm1, sqrt

import numpy as np

from ..backends.cpp import kernels
from ..core import finite, integer, positive, real_array
from ..integrators._increments import euler
from ..interactions import SpringNetwork
from ..observables import OnlineMoments, OnlineObservables


@dataclass
class CoupledResult:
    """Final state, online scalar statistics and optional sampled traces."""

    final_x: np.ndarray
    final_v: np.ndarray | None
    moments: dict[str, OnlineMoments]
    t: np.ndarray | None
    series: dict[str, np.ndarray]
    backend: str


def coupled_langevin(force, x0, *, dt, steps, v0=None, mode="underdamped",
                     mass=1., gamma=1., temperature=1., k_b=1., burn_in=0,
                     stride=1, observables=None, store=False, seed=None,
                     chunk_size=None, backend="auto", args=()):
    """Advance one interacting system with a diagonal thermal bath.

    Use a SpringNetwork or a callable force(t, x, *args) returning the full
    state shape. A custom force uses NumPy by default. Use backend="numba"
    to compile a compatible force. BAOAB integrates underdamped motion.
    Overdamped motion uses Euler-Maruyama. All sites share scalar bath
    parameters and receive independent Wiener increments.

    Burn-in precedes steps. At each stride end the observables mapping
    reduces the state to scalars via fn(t, x, v), with v=None in overdamped
    mode. The default reports spatial mean squares x2 and, if present, v2.
    Only scalar traces are retained when store=True. chunk_size limits the
    number of noise frames prepared at once. No dense coupling is formed.
    """
    if mode not in ("overdamped", "underdamped"):
        raise ValueError("choose overdamped or underdamped")
    inertial = mode == "underdamped"
    if not inertial and v0 is not None:
        raise ValueError("v0 requires underdamped motion")
    h, m = positive(dt, "dt"), positive(mass, "mass")
    g = finite(gamma, "gamma", minimum=0.) if inertial else positive(gamma, "gamma")
    kt = finite(positive(k_b, "k_b")*finite(temperature, "temperature", minimum=0.), "kBT")
    steps, burn_in = integer(steps, "steps"), integer(burn_in, "burn_in", 0)
    stride = integer(stride, "stride")
    positive((burn_in+steps)*h, "duration")
    if not isinstance(store, (bool, np.bool_)):
        raise ValueError("store must be boolean")
    if steps % stride:
        raise ValueError("stride must divide steps")
    x = real_array(x0, "x0").copy(order="C")
    if not x.ndim:
        raise ValueError("supply an array of coordinates")
    if not callable(force):
        raise TypeError("force must be callable")
    if not isinstance(args, tuple):
        raise TypeError("args must be a tuple")
    if isinstance(force, SpringNetwork):
        if args:
            raise ValueError("args apply only to custom forces")
        force._check(x)
    if backend == "auto":
        backend = "cpu" if type(force) is SpringNetwork else "numpy"
    if backend == "numba":
        from ..backends.numba import prepare_langevin

        advance = prepare_langevin(force, inertial, args)
        kick = np.empty_like(x) if inertial else None
    elif backend not in ("cpu", "numpy") or (backend == "cpu" and type(force) is not SpringNetwork):
        raise ValueError("use cpu for SpringNetwork, numba for custom forces or numpy for either")
    if chunk_size is None:
        chunk_size = max(1, min(1024, (2**20)//x.size))
    chunk_size = integer(chunk_size, "chunk_size")
    v = np.empty(0)
    if inertial:
        v = np.zeros_like(x) if v0 is None else np.broadcast_to(real_array(v0, "v0"), x.shape).copy()
        drift, decay = h/(2*m), exp(-g*h/m)
        sigma = sqrt(kt/m * -expm1(-2*g*h/m))
    else:
        drift, decay = h/g, 0.
        sigma = sqrt(2*kt*drift)
    if not np.isfinite([drift, sigma]).all():
        raise ValueError("nonfinite integration coefficients")
    if observables is None:
        observables = {"x2": lambda t, x, v: np.mean(x*x)}
        if inertial:
            observables["v2"] = lambda t, x, v: np.mean(v*v)
    recorder = OnlineObservables(observables)
    moments = recorder.moments
    count = steps//stride
    traces = {name: np.empty(count) for name in moments} if store else {}
    times = (burn_in+stride*np.arange(1, count+1))*h if store else None
    rng = np.random.default_rng(seed)

    def readonly(array):
        view = array.view()
        view.flags.writeable = False
        return view

    def evaluate(tick):
        f = real_array(force(tick*h, readonly(x), *args), "force")
        if f.shape != x.shape:
            raise ValueError("force must have the same shape as x0")
        return f

    if backend == "numpy" and inertial:
        kick = drift*evaluate(0)

    tick = 0
    for sample in range(-1, count):
        end = burn_in+(sample+1)*stride
        while tick < end:
            n = min(chunk_size, end-tick)
            z = rng.standard_normal((n, x.size)) if sigma else np.zeros((n, x.size))
            if backend == "cpu":
                kernels().coupled_advance(x, v, z, force._data, force._offsets,
                                        force._indices, force.spring, force.pinning,
                                        drift, h/2, decay, sigma)
            elif backend == "numba":
                advance(x, v, kick, z, tick, h, drift, decay, sigma)
            else:
                for j in range(n):
                    noise = sigma*z[j].reshape(x.shape)
                    if inertial:
                        v += kick
                        x += (h/2)*v
                        v *= decay
                        v += noise
                        x += (h/2)*v
                        kick = drift*evaluate(tick+j+1)
                        v += kick
                    else:
                        x += euler(evaluate(tick+j), noise, drift)
            del z
            tick += n
            if not np.isfinite(x).all() or not np.isfinite(v).all():
                raise FloatingPointError("nonfinite state, check the force and time step")
        if sample < 0:
            continue
        values = recorder.update(tick*h, readonly(x), readonly(v) if inertial else None)
        if store:
            for name, value in values.items():
                traces[name][sample] = value
    return CoupledResult(x, v if inertial else None, moments, times, traces, backend)
