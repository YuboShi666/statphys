"""Finite-state backward equations and optional free-energy estimators."""
import numpy as np
from scipy.linalg import solve

from ..kinetics import rate_matrix
from .jump import ProbabilityEstimate, current_tail, importance_probability


def _set(states, size):
    states = np.atleast_1d(states)
    if (states.ndim != 1 or not states.size or states.dtype.kind not in "iu" or
            states.min() < 0 or states.max() >= size):
        raise ValueError("expected nonempty state indices")
    return np.isin(np.arange(size), states)


def _boundary(q, known, values, source):
    free = ~known
    if free.any():
        # Every free state must have a directed path to the boundary.
        seen = known.copy()
        while True:
            more = seen | (q[:, seen] > 0).any(axis=1)
            if np.array_equal(more, seen):
                break
            seen = more
        if not seen.all():
            raise ValueError("some states cannot reach the absorbing boundary")
        rhs = source - q[np.ix_(free, known)] @ values[known]
        values[free] = solve(q[np.ix_(free, free)], rhs)
    return values


def mean_first_passage(rates, targets):
    """Expected hitting times for all starting states. Require almost sure absorption."""
    q = rate_matrix(rates)
    return _boundary(q, _set(targets, len(q)), np.zeros(len(q)), -1.)


def committor(rates, a, b):
    """Probability of reaching set B before set A."""
    q = rate_matrix(rates)
    left, right = _set(a, len(q)), _set(b, len(q))
    if (left & right).any():
        raise ValueError("boundary sets must be disjoint")
    return _boundary(q, left | right, right.astype(float), 0.)


def bar(forward, reverse, temperature, *, k_b=1.):
    """Bennett free energy and standard error in work units via PyMBAR."""
    from pymbar.other_estimators import bar as estimate
    from ..ensemble import _thermal_energy
    from ..analysis import _series

    kt = _thermal_energy(temperature, k_b)
    out = estimate(_series(forward)/kt, _series(reverse)/kt)
    return kt*out["Delta_f"], kt*out["dDelta_f"]


def mbar(reduced_potentials, counts, **kwargs):
    """Return the fitted PyMBAR model for reduced energies u_kn and counts N_k."""
    from pymbar import MBAR

    return MBAR(reduced_potentials, counts, **kwargs)
