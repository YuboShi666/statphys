"""Current fluctuations of irreducible, time-homogeneous finite jump processes."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig, eigvals, solve
from scipy.optimize import brentq
from scipy.sparse.csgraph import connected_components

from ..core import finite, real_array
from ..kinetics import _observables, entropy_production, rate_matrix, stationary


def _chain(rates, increments, state_values):
    q = rate_matrix(rates)
    if connected_components(q > 0, connection="strong", return_labels=False) != 1:
        raise ValueError("irreducible chain required")
    g, v = _observables(len(q), increments, state_values)
    return q, g, v


def _tilt(q, g, v, s):
    tilted = q.copy()
    edges = q > 0
    with np.errstate(over="raise", invalid="raise"):
        tilted[edges] *= np.exp(s*g[edges])
        tilted[np.diag_indices(len(q))] += s*v
    if (tilted[edges] <= 0).any():
        raise FloatingPointError("edge underflow in tilted operator")
    return tilted


def tilted_generator(rates, increments, bias, *, state_values=None):
    """Feynman-Kac operator for exp(bias * (sum of jumps + state integral))."""
    return _tilt(*_chain(rates, increments, state_values), finite(bias, "bias"))


def jump_scgf(rates, increments, bias, *, state_values=None):
    """Long-time cumulant generator per unit time for an additive functional."""
    s = finite(bias, "bias")
    op = tilted_generator(rates, increments, s, state_values=state_values)
    return float(eigvals(op).real.max()) if s else 0.


@dataclass(frozen=True)
class CurrentStatistics:
    """Mean per time and asymptotic variance per time of the accumulated observable."""

    mean: float
    variance_rate: float
    stationary: np.ndarray


def current_statistics(rates, increments, *, state_values=None):
    """First two SCGF derivatives via a centered Poisson equation."""
    q, g, v = _chain(rates, increments, state_values)
    p = stationary(rates)
    local = (q*g).sum(axis=1)+v
    mean = float(p @ local)
    # Pin the additive gauge by requiring p @ corrector = 0.
    matrix = q.copy()
    matrix[-1] = p
    rhs = mean-local
    rhs[-1] = 0.
    corrector = solve(matrix, rhs)
    compensated = g+corrector[None, :]-corrector[:, None]
    variance = float(p @ (q*compensated**2).sum(axis=1))
    return CurrentStatistics(mean, variance, p)


def thermodynamic_uncertainty(rates, increments):
    """Steady entropy rate times current variance rate over squared mean current."""
    q, g, _ = _chain(rates, increments, None)
    if not np.array_equal(g, -g.T) or not np.array_equal(q > 0, q.T > 0):
        raise ValueError("use antisymmetric currents on a bidirectional network")
    stats = current_statistics(rates, g)
    traffic = stats.stationary @ (q*abs(g)).sum(axis=1)
    if abs(stats.mean) <= 64*np.finfo(float).eps*traffic:
        raise ValueError("uncertainty ratio is undefined at zero mean current")
    return entropy_production(rates, stats.stationary)*stats.variance_rate/stats.mean**2


@dataclass(frozen=True)
class DrivenProcess:
    """Doob rates and the point (current, rate) on the large-deviation curve."""

    rates: np.ndarray
    right: np.ndarray
    scgf: float
    bias: float
    current: float
    rate: float


def doob_transform(rates, increments, bias, *, state_values=None):
    """Positive right eigenfunction transform of the tilted row generator."""
    q, g, v = _chain(rates, increments, state_values)
    s = finite(bias, "bias")
    if s == 0:
        psi, h = 0., np.ones(len(q))
        driven = np.maximum(q, 0.)
    else:
        op = _tilt(q, g, v, s)
        values, vectors = eig(op)
        j = np.argmax(values.real)
        psi = float(values[j].real)
        h = vectors[:, j].real
        h = h/h[np.argmax(abs(h))]
        if (h <= 0).any() or values[j].imag != 0.:
            raise ArithmeticError("unable to resolve a positive dominant eigenvector")
        np.fill_diagonal(op, 0.)
        with np.errstate(over="raise", invalid="raise"):
            driven = op*h[None, :]/h[:, None]
        if not np.array_equal(driven > 0, q > 0):
            raise ArithmeticError("Doob transform lost a transition")
        # The new escape rate must equal psi - L_s[i,i] in every row.
        escape = psi-np.diag(q)-s*v
        scale = max(abs(psi), np.max(abs(q)), np.max(abs(s*v)))
        if not np.allclose(driven.sum(axis=1), escape, atol=1e-10*scale, rtol=1e-9):
            raise ArithmeticError("inaccurate dominant eigenpair, reduce the tilt")
    p = stationary(driven)
    current = float(p @ ((driven*g).sum(axis=1)+v))
    cost = s*current-psi
    if cost < -1.e-10*max(1., abs(psi)):
        raise ArithmeticError("negative rate from an ill-conditioned tilt")
    return DrivenProcess(driven, h, psi, s, current, max(0., cost))


def jump_rate_function(rates, increments, current, *, bracket=(-2., 2.), state_values=None):
    """Legendre rate I(j) for an interior current with a finite bracketing tilt."""
    target = finite(current, "current")
    bounds = real_array(bracket, "bracket")
    if bounds.shape != (2,) or bounds[0] >= bounds[1]:
        raise ValueError("give an increasing pair of finite biases")

    def residual(s):
        return doob_transform(rates, increments, s, state_values=state_values).current-target

    if residual(bounds[0]) > 0 or residual(bounds[1]) < 0:
        raise ValueError("current outside the tilted means in this bracket")
    s = brentq(residual, *bounds)
    return doob_transform(rates, increments, s, state_values=state_values).rate
