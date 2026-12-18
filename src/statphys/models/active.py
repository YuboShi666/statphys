"""Planar active particles. Use unwrapped trajectories for transport statistics."""
import numpy as np
from scipy.spatial import cKDTree

from ..boundary import periodic
from ..core import Trajectory, finite, integer, positive


def _positions(initial):
    x = np.asarray(initial, float)
    if x.ndim != 2 or not len(x) or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite (particles, 2) coordinates")
    return x.copy()


def _heading(phi):
    return np.column_stack((np.cos(phi), np.sin(phi)))


def active_particles(initial, *, kind, dt, steps, speed, rate, diffusion=0.,
                     drift=None, stride=1, seed=None):
    """ABP, RTP or AOUP with matched stationary RMS speed and velocity decay rate.

    Propulsion endpoints use the exact free transition at each grid time.
    Positions use left-point drift and propulsion plus translational Brownian noise.
    The optional drift(t, positions) must return a velocity array of the same shape.
    """
    x = _positions(initial)
    if kind not in ("abp", "rtp", "aoup"):
        raise ValueError("kind must be abp, rtp or aoup")
    n, stride = integer(steps, "steps"), integer(stride, "stride")
    if n % stride:
        raise ValueError("stride must divide steps")
    h, speed = positive(dt, "dt"), finite(speed, "speed", minimum=0)
    decay = h*finite(rate, "rate", minimum=0)
    sigma = np.sqrt(2*h*finite(diffusion, "diffusion", minimum=0))
    rng = np.random.default_rng(seed)
    if kind == "aoup":
        v = (speed/np.sqrt(2))*rng.normal(size=x.shape)
        rho = np.exp(-decay)
        scale = speed*np.sqrt(-.5*np.expm1(-2*decay))
    else:
        phi = rng.uniform(0, 2*np.pi, len(x))
        v = speed*_heading(phi)
    pos = np.empty((n//stride+1, *x.shape))
    vel = np.empty_like(pos)
    pos[0], vel[0] = x, v
    for i in range(n):
        dx = h*v
        if drift is not None:
            u = np.asarray(drift(i*h, x), float)
            if u.shape != x.shape or not np.isfinite(u).all():
                raise ValueError("invalid particle drift")
            dx += h*u
        if sigma:
            dx += sigma*rng.normal(size=x.shape)
        x += dx
        if kind == "aoup":
            v = rho*v + scale*rng.normal(size=x.shape)
        else:
            if kind == "abp":
                phi += np.sqrt(2*decay)*rng.normal(size=len(x))
            else:
                mask = rng.random(len(x)) < -np.expm1(-decay)
                phi[mask] = rng.uniform(0, 2*np.pi, mask.sum())
            v = speed*_heading(phi)
        if (i+1) % stride == 0:
            pos[(i+1)//stride], vel[(i+1)//stride] = x, v
    return Trajectory(h*stride*np.arange(len(pos)), pos, vel)


def vicsek(initial, headings, *, box, radius, speed, dt, steps, noise=0., seed=None):
    """Periodic metric alignment including self. Move using the new noisy heading."""
    x = _positions(initial)
    side = positive(box, "box")
    x = periodic(x, 0., side)
    phi = np.asarray(headings, float)
    if phi.shape != (len(x),) or not np.isfinite(phi).all():
        raise ValueError("expected one heading per particle")
    r, h = positive(radius, "radius"), positive(dt, "dt")
    n, v = integer(steps, "steps"), finite(speed, "speed", minimum=0)
    width = finite(noise, "noise", minimum=0)
    rng = np.random.default_rng(seed)
    pos = np.empty((n+1, *x.shape))
    vel = np.empty_like(pos)
    pos[0], vel[0] = x, v*_heading(phi)
    for i in range(1, n+1):
        pairs = cKDTree(x, boxsize=side).query_pairs(r, output_type="ndarray")
        a, b = pairs.T
        z = np.exp(1j*phi)
        local = z.copy()
        np.add.at(local, a, z[b])
        np.add.at(local, b, z[a])
        phi = np.where(abs(local) > 1.e-14, np.angle(local), phi)
        phi += rng.uniform(-width/2, width/2, len(x))
        vel[i] = v*_heading(phi)
        x = periodic(x+h*vel[i], 0., side)
        pos[i] = x
    return Trajectory(h*np.arange(n+1), pos, vel)
