"""Vision-cone spins. Array directions are right, up, left, down in that order."""
from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.ndimage import gaussian_filter

from ..core import finite, integer
from ..observables.angles import _angles
from ..observables.angles import vortex_charge as vortex_charge


@dataclass(frozen=True)
class NonreciprocalXY:
    """Periodic nearest-neighbor model. Full aperture in degrees, spins in radians."""

    size: tuple[int, int]
    coupling: float = 1.
    vision_angle: float | None = None
    alpha: float | None = None
    drive: tuple[float, float, float] = (0., 0., 0.)
    weights: tuple[float, float, float, float] = (1., 1., 1., 1.)

    def __post_init__(self):
        shape = tuple(integer(n, "side length", 2) for n in self.size)
        if len(shape) != 2:
            raise ValueError("size must be (rows, columns)")
        default = 306. if self.alpha is None else 360.
        angle = default if self.vision_angle is None else finite(self.vision_angle, "vision_angle")
        if self.alpha is not None and angle != 360:
            raise ValueError("choose either an exponential gate or a hard aperture")
        if not 0 < angle <= 360:
            raise ValueError("vision_angle must lie in (0, 360]")
        if self.alpha is not None:
            object.__setattr__(self, "alpha", finite(self.alpha, "alpha"))
            if abs(self.alpha) > 700:
                raise ValueError("alpha exceeds the exponential range")
        for key, n in (("drive", 3), ("weights", 4)):
            values = tuple(finite(v, key) for v in getattr(self, key))
            if len(values) != n:
                raise ValueError(f"{key} requires {n} values")
            object.__setattr__(self, key, values)
        object.__setattr__(self, "size", shape)
        object.__setattr__(self, "coupling", finite(self.coupling, "coupling"))
        object.__setattr__(self, "vision_angle", angle)

    @property
    def half_angle(self):
        return pi*(self.vision_angle/360)

    @property
    def couplings(self):
        return tuple(finite(self.coupling*w, "directional coupling") for w in self.weights)

    @property
    def driven(self):
        ax, ay, omega = self.drive
        return bool(omega and (ax or ay))

    def initial_state(self, style="ordered", *, angle=0., seed=None):
        """Generate deterministic patterns or seeded, independent or smoothed angles."""
        rows, cols = self.size
        i, j = np.indices(self.size)
        if style == "ordered":
            return np.full(self.size, finite(angle, "angle") % (2*pi))
        if style in ("random", "disordered"):
            a = np.random.default_rng(seed).uniform(0., 2*pi, self.size)
            if style == "random":
                return a
            # An arithmetic average of wrapped phases would create a preferred direction.
            z = gaussian_filter(np.exp(1j*a), sigma=1., mode="wrap")
            return np.angle(z) % (2*pi)
        if style == "wave":
            return (1 + np.cos(4*pi*j/cols))*pi
        if style == "block":
            return np.where((j >= cols/4) & (j < 3*cols/4), 0., pi/2)
        if style == "vortex":
            return (np.arctan2(i-rows//3, j-cols//3) -
                    np.arctan2(i-2*rows//3, j-2*cols//3)) % (2*pi)
        raise ValueError("unknown initial condition")

    def torque(self, theta, time=0.):
        """Deterministic torque before dividing by friction."""
        return self._torque(_angles(theta, self.size), np, finite(time, "time"))

    def directed_energy(self, theta):
        """Sum outgoing alignment energies, without the drive or a factor of 1/2."""
        return float(self._torque(_angles(theta, self.size), np, 0., energy=True))

    def bonds(self, theta):
        """Instantaneous outgoing weights, last axis ordered right, up, left, down."""
        x = _angles(theta, self.size)
        return np.stack([np.broadcast_to(self._bond(d, x, np), self.size)
                         for d in range(4)], axis=-1)

    def _bond(self, d, theta, xp):
        if self.alpha is not None:
            gate = xp.exp(self.alpha*xp.cos(d*pi/2-theta))
        elif self.vision_angle == 360:
            gate = 1.
        else:
            # Exclude floating-point ties at both boundaries.
            diff = xp.abs(d*pi/2-theta)
            gate = xp.minimum(diff, 2*pi-diff) < self.half_angle*(1-1e-15)
        return self.couplings[d]*gate

    def _torque(self, theta, xp, time, energy=False):
        ax, ay, omega = self.drive
        phase = np.sin(time*omega)
        total = xp.zeros_like(theta)
        for d, (axis, shift, drive) in enumerate(((1,-1,ax), (0,1,ay), (1,1,-ax), (0,-1,-ay))):
            delta = xp.roll(theta, shift, axis)-theta
            term = -xp.cos(delta) if energy else xp.sin(delta + drive*phase)
            total += self._bond(d, theta, xp)*term
        return total.sum() if energy else total


class XY(NonreciprocalXY):
    """Reciprocal nearest-neighbor model."""

    def __init__(self, size, coupling=1.):
        super().__init__(size, coupling, 360.)

    def energy(self, theta):
        """Hamiltonian with each undirected bond counted once."""
        return .5*self.directed_energy(theta)
