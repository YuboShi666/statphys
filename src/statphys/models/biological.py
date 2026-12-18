"""Small continuous-time population models compatible with the jump engine."""
import numpy as np

from ..core import integer, positive


def birth_death_rates(birth, death):
    """Finite counts 0..K with rates n -> n+1 and n -> n-1 respectively."""
    up, down = np.asarray(birth, float), np.asarray(death, float)
    if (up.ndim != 1 or up.size < 2 or down.shape != up.shape or
            not np.isfinite([up, down]).all() or (up < 0).any() or (down < 0).any()):
        raise ValueError("supply two equal nonnegative finite rate vectors")
    if down[0] or up[-1]:
        raise ValueError("outward rates at the two boundaries must vanish")
    return np.diag(up[:-1], 1) + np.diag(down[1:], -1)


def moran_rates(population, *, fitness=1., event_rate=1.):
    """Mutant count in a fixed population, with independent parent and death draws.

    Mutant fitness is relative to wild type. Each individual contributes event_rate
    attempted replacements per unit time. Null replacements are thinned out.
    """
    n = integer(population, "population", 2)
    f = positive(fitness, "fitness")
    clock = positive(event_rate, "event_rate")
    i = np.arange(n+1, dtype=float)
    wild = n-i
    denominator = wild+f*i
    return birth_death_rates(clock*wild*(f*i/denominator), clock*i*(wild/denominator))
