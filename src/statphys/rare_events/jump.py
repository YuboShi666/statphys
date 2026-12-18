"""Finite-horizon importance sampling of continuous-time Markov events."""
from dataclasses import dataclass

import numpy as np

from ..core import finite, integer, real_array
from ..jump import gillespie_ensemble
from ..nonequilibrium import doob_transform


@dataclass(frozen=True)
class ProbabilityEstimate:
    """Ordinary importance estimate and sampling diagnostics across independent paths."""

    probability: float
    log_probability: float
    sem: float
    relative_error: float
    effective_hits: float
    hits: int
    paths: int


def importance_probability(event, log_weights):
    """Estimate E_proposal[1_event * target/proposal] in log space.

    Weights include all changes of path measure, including the endpoint dwell.
    No self-normalization or clipping is applied. No hits give undefined SEM.
    """
    mask = np.asarray(event)
    logw = real_array(log_weights, "log_weights")
    if mask.dtype.kind != "b" or mask.ndim != 1 or mask.shape != logw.shape or len(mask) < 2:
        raise ValueError("expected matching Boolean and log-weight vectors of length >= 2")
    n = len(mask)
    selected = logw[mask]
    k = len(selected)
    if not k:
        return ProbabilityEstimate(0., -np.inf, np.nan, np.inf, 0., 0, n)
    largest = selected.max()
    scaled = np.exp(selected-largest)
    total = scaled.sum()
    log_p = float(largest+np.log(total/n))
    # Include all non-hits as zero contributions in the variance.
    center = total/n
    ss = ((scaled-center)**2).sum() + (n-k)*center**2
    relative = float(np.sqrt(ss*n/(n-1))/total)
    ess = float(total**2/(scaled @ scaled))
    with np.errstate(over="raise", under="ignore"):
        p = float(np.exp(log_p))
        sem = float(np.exp(log_p+np.log(relative))) if relative else 0.
    return ProbabilityEstimate(p, log_p, sem, relative, ess, k, n)


def current_tail(rates, increments, initial, t_end, *, threshold, bias, paths,
                 side="above", state_values=None, seed=None, workers=1,
                 max_events=10_000_000):
    """Estimate an inclusive tail of the time-averaged observable via Doob rates."""
    if side not in ("above", "below"):
        raise ValueError("choose above or below")
    cutoff = finite(threshold, "threshold")
    driven = doob_transform(rates, increments, bias, state_values=state_values)
    sample = gillespie_ensemble(
        rates, initial, t_end, paths=integer(paths, "paths", 2), increments=increments,
        state_values=state_values, proposal=driven.rates, seed=seed, workers=workers,
        max_events=max_events)
    event = sample.current >= cutoff if side == "above" else sample.current <= cutoff
    return importance_probability(event, sample.log_weight)
