"""Classical trajectory thermodynamics and characteristic functions."""
import numpy as np
from scipy.linalg import expm
from scipy.special import logsumexp

from .fluctuations import (
    CurrentStatistics, DrivenProcess, current_statistics, doob_transform, jump_rate_function,
    jump_scgf, thermodynamic_uncertainty, tilted_generator,
)
from .protocol import EntropyBudget, entropy_budget, hatano_sasa, trajectory_entropy
from ..core import integer, finite
from ..ensemble import _thermal_energy
from ..kinetics import _probability, rate_matrix, stationary


def _characteristic(generator, p0, times):
    times = np.asarray(times, float)
    if times.ndim > 1 or not times.size or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("times must be a nonnegative scalar or vector")
    out = np.array([(p0 @ expm(t*generator)).sum() for t in times.ravel()])
    return out if times.ndim else out[0]


def phase_factor(times, rates, frequency, *, initial=None):
    """Characteristic function of the time-integrated state frequency."""
    q = rate_matrix(rates)
    p = stationary(rates) if initial is None else _probability(initial, len(q))
    omega = np.asarray(frequency, float)
    if omega.shape != (len(q),) or not np.isfinite(omega).all():
        raise ValueError("expected one finite frequency per state")
    return _characteristic(q + 1j*np.diag(omega), p, times)


def edge_characteristic(rates, time, chi, i=0, j=1, *, initial=None):
    """E[exp(i chi (N_ij - N_ji))] with unchanged diagonal escape rates."""
    q = rate_matrix(rates).astype(complex)
    i, j = integer(i, "i", 0), integer(j, "j", 0)
    if i == j or max(i, j) >= len(q):
        raise ValueError("choose an edge between distinct states in the chain")
    p = stationary(rates) if initial is None else _probability(initial, len(q))
    phase = np.exp(1j*finite(chi, "chi"))
    q[i, j] *= phase
    q[j, i] *= phase.conjugate()
    return _characteristic(q, p, time)


def jarzynski(work, temperature, *, k_b=1.):
    """Free-energy change from work done on systems initially at equilibrium."""
    w = np.asarray(work, float)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all():
        raise ValueError("supply a nonempty finite vector of work values")
    kt = _thermal_energy(temperature, k_b)
    with np.errstate(over="ignore"):
        return float(w.min() - kt*(logsumexp(-(w-w.min())/kt)-np.log(len(w))))


def detailed_balance(rates, *, probabilities=None, rtol=1e-10):
    """Test pairwise equality of forward and reverse probability fluxes."""
    q = rate_matrix(rates)
    p = stationary(rates) if probabilities is None else _probability(probabilities, len(q))
    flow = p[:, None]*q
    return bool(np.allclose(flow, flow.T, atol=0., rtol=finite(rtol, "rtol", minimum=0)))


def crooks_log_ratio(work, delta_f, temperature, *, k_b=1.):
    """Predicted log[P_F(W)/P_R(-W)] for conjugate equilibrium protocols."""
    w = np.asarray(work, float)
    if not np.isfinite(w).all():
        raise ValueError("expected finite work")
    return (w-finite(delta_f, "delta_f"))/_thermal_energy(temperature, k_b)


def step_response(covariance, temperature, *, k_b=1.):
    """Classical equilibrium FDT for a step field conjugate to the observable."""
    from ..analysis import _series

    c = _series(covariance)
    return (c[0]-c)/_thermal_energy(temperature, k_b)


def green_kubo(correlation, dt, *, prefactor=1.):
    """Running trapezoidal integral from lag zero with a specified physical prefactor."""
    from scipy.integrate import cumulative_trapezoid
    from ..analysis import _series
    from ..core import positive

    return finite(prefactor, "prefactor")*cumulative_trapezoid(
        _series(correlation), dx=positive(dt, "dt"), initial=0.)
