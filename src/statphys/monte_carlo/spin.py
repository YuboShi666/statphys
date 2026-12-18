"""Replica exchange, density of states, and vision-cone Monte Carlo."""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..backends.cpp import kernels
from ..core import finite, integer, positive
from ..dynamics import XYResult
from ..ising import _spins
from ..models import NonreciprocalXY
from ..observables import OnlineMoments
from ..observables.angles import _angles
from ..random import native_seed


@dataclass
class ReplicaRun:
    temperatures: np.ndarray
    energy: np.ndarray
    magnetization: np.ndarray
    final_spins: np.ndarray
    accepted: np.ndarray
    proposed: np.ndarray


def parallel_tempering(spins, temperatures, *, samples=1000, burn_in=200,
                       interval=1, coupling=1., field=0., k_b=1., seed=None):
    """Ising replicas indexed by temperature with alternating adjacent swaps."""

    temps = np.asarray(temperatures, float)
    if (temps.ndim != 1 or len(temps) < 2 or (np.diff(temps) <= 0).any()
            or not np.isfinite(temps).all() or temps[0] <= 0):
        raise ValueError("use at least two increasing, positive temperatures")
    outputs = kernels().spin_run(_spins(spins), 1/(temps*positive(k_b, "k_b")),
                               finite(coupling, "coupling"), finite(field, "field"),
                               integer(samples, "samples"), integer(burn_in, "burn_in", 0),
                               integer(interval, "interval"), 3, native_seed(seed))
    return ReplicaRun(temps.copy(), *outputs)


@dataclass
class DensityOfStates:
    energy: np.ndarray
    log_density: np.ndarray
    histogram: np.ndarray
    attempts: int
    log_factor: float
    converged: bool


def wang_landau(spins, *, max_steps=1_000_000, check_every=1000,
                flatness=.8, tolerance=1e-6, seed=None):
    """Estimate the DOS of the unit-coupling zero-field even square Ising lattice."""

    x = _spins(spins)
    log_g, hist, attempts, log_f = kernels().wang_landau(
        x, integer(max_steps, "max_steps"), integer(check_every, "check_every"),
        finite(flatness, "flatness"), finite(tolerance, "tolerance"), native_seed(seed))
    bins = np.delete(np.arange(x.size+1), [1, x.size-1])
    log_g = log_g[bins]
    log_g += x.size*np.log(2.) - logsumexp(log_g)
    return DensityOfStates(4*bins-2*x.size, log_g, hist[bins],
                           attempts, log_f, log_f <= tolerance)


# Keep the native dispatch codes stable. "averaged" is the original spelling.
_CONE_RULES = {"constrained": 0, "averaged": 0, "selfish": 1, "joint": 2}


def _cone_rule(model, rule):
    if not isinstance(model, NonreciprocalXY) or model.driven:
        raise ValueError("use an undriven XY model")
    if rule not in _CONE_RULES:
        raise ValueError(f"choose a rule from {tuple(_CONE_RULES)}")
    return _CONE_RULES[rule]


def constrained_glauber(model, temperature, *, sweeps, initial="ordered",
                        burn_in=0, stride=1, delta=0.1, seed=None, sample_at="end"):
    """Simulate mirror-constrained Glauber dynamics on an undriven XY lattice.

    Each sweep makes one random proposal per spin on average, with replacement.
    The proposal is a uniform increment in [-delta, delta] radians. Temperature
    is positive and includes Boltzmann's constant. The native CPU loop averages
    the old and proposed outgoing couplings, eliminating the auxiliary spins.

    sweeps counts production sweeps. burn_in and stride are also in sweeps.
    stride must divide sweeps. Return an XYResult with observation times in
    sweeps including burn-in, sampled at the start or end of each interval.

    References
    ----------
    Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
    Hamiltonian description of non-reciprocal interactions,
    Nature Physics 22, 1350–1359 (2026), Eq. (6).
    https://doi.org/10.1038/s41567-026-03317-0
    """
    _cone_rule(model, "constrained")
    n = model.size[0]*model.size[1]
    return cone_monte_carlo(
        model, temperature, steps=n*integer(sweeps, "sweeps"), initial=initial,
        burn_in=n*integer(burn_in, "burn_in", 0), stride=n*integer(stride, "stride"),
        rule="constrained", diff_max=positive(delta, "delta"), seed=seed, sample_at=sample_at)


def cone_monte_carlo(model, temperature, *, steps, initial="ordered", burn_in=0,
                     stride=1, rule="averaged", diff_max=None, seed=None,
                     sample_at="end"):
    """Count steps, burn_in and stride in single-site attempts. Return time in sweeps.

    The averaged and constrained rules implement the same update in Eq. (6)
    of the reference below. Both default to diff_max=pi/11 here.
    Use constrained_glauber for sweep counts and the Fig. 3 width of 0.1.
    The selfish rule uses outgoing energy and defaults to pi. The joint rule
    uses the full directed energy difference and defaults to pi/11.

    References
    ----------
    Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
    Hamiltonian description of non-reciprocal interactions,
    Nature Physics 22, 1350–1359 (2026), Eq. (6).
    https://doi.org/10.1038/s41567-026-03317-0
    """
    code = _cone_rule(model, rule)
    if sample_at not in ("start", "end"):
        raise ValueError("invalid sampling convention")
    n = integer(steps, "steps")
    burn = integer(burn_in, "burn_in", 0)
    stride = integer(stride, "stride")
    if n % stride:
        raise ValueError("stride must divide production steps")
    width = np.pi if rule == "selfish" else np.pi/11
    if diff_max is not None:
        width = positive(diff_max, "diff_max")
    rng = np.random.default_rng(seed)
    if isinstance(initial, str):
        initial = model.initial_state(initial, seed=rng)
    x = _angles(initial, model.size)
    final, block = kernels().cone_mc(
        x, model.couplings, model.half_angle, model.alpha, positive(temperature, "temperature"),
        width, n, burn, stride, code, native_seed(rng), sample_at == "start")
    names = ("magnetization", "directed_energy", "column_x", "column_y")
    series = dict(zip(names, block.T))
    moments = {key: OnlineMoments().update(y) for key, y in series.items()}
    t = (burn+(np.arange(len(block)) + int(sample_at == "end"))*stride)/x.size
    return XYResult(final, moments, t, series, "cpu")


def cone_delta_energy(model, theta, site, proposal, *, rule="constrained"):
    """Evaluate a single-site Glauber increment for an absolute angle in radians.

    The constrained rule uses the cross difference of the embedded
    Hamiltonian in Eq. (6). Only the four outgoing bonds enter the reduced
    expression. The selfish and joint rules use different energy differences.
    The input field is unchanged.

    References
    ----------
    Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
    Hamiltonian description of non-reciprocal interactions,
    Nature Physics 22, 1350–1359 (2026), Eq. (6).
    https://doi.org/10.1038/s41567-026-03317-0
    """
    code = _cone_rule(model, rule)
    x = _angles(theta, model.size)
    row, col = site
    k = np.ravel_multi_index((row, col), model.size)
    return kernels().cone_delta(x, model.couplings, model.half_angle, model.alpha, k,
                                finite(proposal, "proposal"), code)


def cone_acceptance(model, theta, site, proposal, temperature, *, rule="averaged"):
    """Glauber probability for an absolute angle at (row, column) in radians.

    The averaged and constrained rules are aliases. For those rules the
    increment in cone_delta_energy follows Eq. (6) of the reference below.

    References
    ----------
    Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
    Hamiltonian description of non-reciprocal interactions,
    Nature Physics 22, 1350–1359 (2026), Eq. (6).
    https://doi.org/10.1038/s41567-026-03317-0
    """
    from scipy.special import expit

    delta = cone_delta_energy(model, theta, site, proposal, rule=rule)
    return float(expit(-delta/positive(temperature, "temperature")))
