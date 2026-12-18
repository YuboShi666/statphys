"""Physical model definitions."""
from .xy import NonreciprocalXY, XY, vortex_charge

__all__ = ["NonreciprocalXY", "XY", "vortex_charge"]

from .collective import heisenberg, kinetic_ising, kuramoto
from .active import active_particles, vicsek

__all__ += ["heisenberg", "kinetic_ising", "kuramoto", "active_particles", "vicsek"]

from .biological import birth_death_rates, moran_rates

__all__ += ["birth_death_rates", "moran_rates"]
