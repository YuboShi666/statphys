"""Finite-state continuous-time Markov chains with row probabilities."""
import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components

from .core import real_array


def rate_matrix(rates):
    """Build Q from nonnegative transition rates i -> j with zero diagonal."""
    r = real_array(rates, "rates")
    if (r.ndim != 2 or not r.size or r.shape[0] != r.shape[1]
            or not np.isfinite(r).all() or (r < 0).any() or np.diag(r).any()):
        raise ValueError("rates must be nonnegative, finite, square with zero diagonal")
    with np.errstate(over="raise"):
        return r - np.diag(r.sum(axis=1))


def _probability(p, size):
    p = real_array(p, "probabilities")
    if (p.shape != (size,) or (p < 0).any()
            or not np.isclose(p.sum(), 1., rtol=0., atol=1e-11)):
        raise ValueError("expected a normalized nonnegative probability vector")
    return p / p.sum()


def stationary(rates):
    """Unique stationary distribution. Reject nonunique stationary subspaces."""
    q = rate_matrix(rates)
    # Transient states have exactly zero mass. A roundoff residual on a
    # one-way edge would spuriously give infinite steady entropy production.
    count, labels = connected_components(q > 0, directed=True, connection="strong")
    i, j = np.nonzero(q > 0)
    closed = np.ones(count, dtype=bool)
    closed[labels[i][labels[i] != labels[j]]] = False
    if closed.sum() != 1:
        raise ValueError("nonunique stationary distribution")
    mask = closed[labels]
    p = np.zeros(len(q))
    if mask.sum() == 1:
        p[mask] = 1.
        return p
    sub = q[np.ix_(mask, mask)]
    # Solve for the invariant measure of the embedded jump chain, then
    # divide by escape rates to restore continuous-time residence weights.
    escape = -np.diag(sub)
    a = (sub/escape[:, None]).T.copy()
    a[-1] = 1.
    rhs = np.zeros(len(sub))
    rhs[-1] = 1.
    weights = np.linalg.solve(a, rhs)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ArithmeticError("ill-conditioned stationary distribution")
    log_p = np.log(weights)-np.log(escape)
    p[mask] = np.exp(log_p-log_p.max())
    return p/p.sum()


def master_equation(rates, initial, times):
    """Evaluate p(0) exp(t Q) on nonnegative increasing observation times."""
    q = rate_matrix(rates)
    p = _probability(initial, len(q))
    t = np.asarray(times, float)
    if (t.ndim != 1 or not t.size or not np.isfinite(t).all()
            or t[0] < 0 or (np.diff(t) < 0).any()):
        raise ValueError("expected sorted finite nonnegative times")
    out = np.empty((len(t), len(q)))
    # Reuse a single propagator on a uniform grid.
    dt = np.diff(t)
    uniform = (dt.size > 0 and np.allclose(dt, dt[0], atol=0., rtol=1e-12))
    transition = expm(q*dt[0]) if uniform else None
    for i, time in enumerate(t):
        if i and uniform:
            p = p @ transition
        else:
            elapsed = time - (t[i-1] if i else 0.)
            if elapsed:
                p = p @ expm(q*elapsed)
        if not np.isfinite(p).all() or p.min() < -1e-10 or abs(p.sum()-1) > 1e-9:
            raise ArithmeticError("unstable propagator; check rates and time units")
        p = p.clip(0.)
        p /= p.sum()
        out[i] = p
    return out


def currents(rates, probabilities):
    """Net probability currents J_ij = p_i r_ij - p_j r_ji."""
    q = rate_matrix(rates)
    flow = _probability(probabilities, len(q))[:, None]*q
    return flow-flow.T


def entropy_production(rates, probabilities, *, k_b=1.):
    """Instantaneous total entropy production rate in units of k_b per time."""
    if not np.isfinite(k_b) or k_b <= 0:
        raise ValueError("expected positive finite k_b")
    q = rate_matrix(rates)
    flow = _probability(probabilities, len(q))[:, None]*q
    i, j = np.triu_indices(len(q), 1)
    a, b = flow[i, j], flow[j, i]
    if np.any((a == 0) != (b == 0)):
        return np.inf
    active = a > 0
    net = a[active]-b[active]
    return float(k_b*np.sum(net*(np.log(a[active])-np.log(b[active]))))


def _observables(n, increments, state_values):
    g = np.zeros((n, n)) if increments is None else real_array(increments, "increments")
    v = np.zeros(n) if state_values is None else real_array(state_values, "state_values")
    if g.shape != (n, n) or np.diag(g).any() or v.shape != (n,):
        raise ValueError("expected zero-diagonal edge increments and one value per state")
    return g, v
