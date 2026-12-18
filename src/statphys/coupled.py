"""Compatibility imports for the original coupled dynamics interface."""
from .dynamics.coupled import CoupledResult, coupled_langevin
from .interactions import SpringNetwork

__all__ = ["CoupledResult", "SpringNetwork", "coupled_langevin"]
