"""Path entropy and finite switching protocols for even Markov states."""
from dataclasses import dataclass

import numpy as np

from ..core import real_array
from ..jump import ProtocolPath, SemiMarkovPath
from ..kinetics import _probability, rate_matrix, stationary


@dataclass(frozen=True)
class EntropyBudget:
    """Dimensionless stochastic entropy change of system and medium."""

    system: float
    medium: float

    @property
    def total(self):
        return self.system+self.medium


def entropy_budget(path, rates=None, *, initial=None, final=None):
    """Split total path entropy into endpoint and jump terms in units of k_B.

    The conjugate experiment reverses the schedule of the same rate matrices.
    A protocol requires both endpoint laws. Constant rates default to stationarity.
    """
    a, b = path.states[:-1], path.states[1:]
    n = path.n_states
    if isinstance(path, SemiMarkovPath):
        raise ValueError("semi-Markov entropy requires the full holding-time laws")
    if isinstance(path, ProtocolPath):
        if rates is not None:
            raise ValueError("protocol paths already contain their rates")
        forward = path.rates[path.stages, a, b]
        reverse = path.rates[path.stages, b, a]
    else:
        r = real_array(rates, "rates")
        if len(rate_matrix(r)) != n:
            raise ValueError("path and rate matrix have different state counts")
        forward, reverse = r[a, b], r[b, a]
        if initial is None and final is None:
            initial = final = stationary(r)
    if initial is None or final is None:
        raise ValueError("supply both endpoint distributions")
    p, q = _probability(initial, n), _probability(final, n)
    i, j = path.states[0], path.states[-1]
    if p[i] == 0 or (forward == 0).any():
        raise ValueError("path is impossible under the forward process")
    system = float(np.log(p[i])-np.log(q[j])) if q[j] else np.inf
    medium = float(np.sum(np.log(forward)-np.log(reverse))) if np.all(reverse) else np.inf
    return EntropyBudget(system, medium)


def trajectory_entropy(path, rates=None, *, initial=None, final=None):
    """Total entropy in k_B units under reversal of even states and the protocol."""
    return entropy_budget(path, rates, initial=initial, final=final).total


def hatano_sasa(path):
    """Sum log(pi_old(x)/pi_new(x)) at the rate switches of a protocol."""
    if not isinstance(path, ProtocolPath):
        raise TypeError("expected a path from protocol_gillespie")
    pi = np.array([stationary(r) for r in path.rates])
    if (pi <= 0).any():
        raise ValueError("positive instantaneous stationary laws required")
    x = path.at(path.switches)
    k = np.arange(len(x))
    return float(np.sum(np.log(pi[k, x])-np.log(pi[k+1, x])))
