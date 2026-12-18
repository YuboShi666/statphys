"""Optional posterior sampling and signal analysis."""
import numpy as np

from ..analysis import noise_spectrum
from ..core import integer


def ensemble_sample(log_prob, initial, *, steps, seed=None, **kwargs):
    """Run emcee with an independent random state and return the sampler."""
    from emcee import EnsembleSampler

    points = np.asarray(initial, float)
    if points.ndim != 2 or not points.size or not np.isfinite(points).all():
        raise ValueError("supply finite initial walkers by parameter")
    sampler = EnsembleSampler(*points.shape, log_prob, **kwargs)
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(points, integer(steps, "steps"))
    return sampler


__all__ = ["ensemble_sample", "noise_spectrum"]
