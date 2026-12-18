"""Metropolis–Hastings with a user-supplied log density and proposal."""
from dataclasses import dataclass, field

import numpy as np

from ..core import finite, integer, positive
from ..observables import OnlineMoments


@dataclass(frozen=True)
class MCMCRun:
    """Post-burn-in draws, their log densities and the acceptance fraction before thinning."""

    samples: np.ndarray | None
    log_density: np.ndarray | None
    acceptance: float
    final_state: np.ndarray | None = None
    moments: dict[str, OnlineMoments] = field(default_factory=dict)


def _log_value(value):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "iuf" or np.isnan(a) or np.isposinf(a):
        raise ValueError("log density must be a finite scalar or negative infinity")
    return float(a)


def metropolis_hastings(log_density, initial, *, samples, burn_in=0, stride=1,
                        scale=None, proposal=None, log_proposal=None, seed=None,
                        store=True, observables=None):
    """Sample an unnormalized density with a Gaussian random walk or proposal(rng, x).

    For an asymmetric proposal supply log_proposal(destination, source).
    A custom proposal without this function is assumed symmetric.
    Pass a mapping of names to scalar functions of the full array state.
    With store=False retain only the final state, acceptance and moments.
    """
    count = integer(samples, "samples")
    burn, stride = integer(burn_in, "burn_in", 0), integer(stride, "stride")
    if proposal is None:
        if log_proposal is not None:
            raise ValueError("log_proposal requires a custom proposal")
        scale = 1. if scale is None else positive(scale, "scale")
    elif scale is not None:
        raise ValueError("scale applies only to Gaussian proposals")
    rng = np.random.default_rng(seed)
    x = np.asarray(initial)
    if x.dtype.kind not in "iuf" or not x.size or not np.isfinite(x).all():
        raise ValueError("supply a finite real initial state")
    x = x.astype(float, copy=True)
    x.flags.writeable = False
    current = _log_value(log_density(x))
    if not np.isfinite(current):
        raise ValueError("initial state must lie in the support of the density")
    metrics = {} if observables is None else dict(observables)
    if any(not isinstance(k, str) or not k or not callable(fn) for k, fn in metrics.items()):
        raise ValueError("expected named observable callbacks")
    moments = {k: OnlineMoments() for k in metrics}
    draws = np.empty((count, *x.shape)) if store else None
    logp = np.empty(count) if store else None
    accepted = 0
    for i in range(1, burn+count*stride+1):
        value = x+rng.normal(scale=scale, size=x.shape) if proposal is None else proposal(rng, x)
        y = np.asarray(value)
        if y.shape != x.shape or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
            raise ValueError("proposal must preserve state shape and be finite")
        y = y.astype(float, copy=True)
        y.flags.writeable = False
        proposed = _log_value(log_density(y))
        log_ratio = proposed-current
        if log_proposal is not None and np.isfinite(proposed):
            forward = _log_value(log_proposal(y, x))
            if not np.isfinite(forward):
                raise ValueError("proposal has zero forward density")
            log_ratio += _log_value(log_proposal(x, y))-forward
        if np.isnan(log_ratio):
            raise FloatingPointError("undefined log acceptance ratio")
        if log_ratio >= 0 or -rng.exponential() < log_ratio:
            x, current = y, proposed
            if i > burn:
                accepted += 1
        if i > burn and (i-burn) % stride == 0:
            k = (i-burn)//stride-1
            if store:
                draws[k] = x
                logp[k] = current
            for name, fn in metrics.items():
                value = fn(x)
                if np.ndim(value) != 0:
                    raise ValueError("observables must return scalars")
                moments[name].update([finite(value, name)])
    return MCMCRun(draws, logp, accepted/(count*stride), x, moments)
