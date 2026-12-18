"""Independent vector implementation for NumPy and optional CuPy."""
import numpy as np

from ..observables.angles import _charge, _order


def advance(model, theta, noise, h, sigma, kt, stride, offset, entropy, names,
            xp, dt, start, heun, before):
    record = "entropy_production" in names
    if before:
        offset = (offset-1) % stride
    out = xp.empty(((offset+len(noise))//stride, len(names)))
    force = model._torque(theta, xp, start*dt)
    for step, z in enumerate(noise, 1):
        prior = theta
        i = offset+step
        end = (start+step)*dt
        increment = h*force + sigma*z
        if heun:
            predictor = model._torque((theta+increment) % (2*np.pi), xp, end)
            increment = .5*h*(force+predictor) + sigma*z
        theta = (theta + increment) % (2*np.pi)
        next_force = model._torque(theta, xp, end)
        if record:
            entropy += xp.mean((force + next_force)*(
                .5*increment + .25*h*(next_force-force)))
        force = next_force
        if i % stride == 0:
            observed = prior if before else theta
            for j, name in enumerate(names):
                if name == "magnetization":
                    value = _order(observed, xp)
                elif name == "correlation":
                    value = sum(xp.cos(xp.roll(observed, -1, k)-observed).mean()
                                for k in (0, 1)) / 2
                elif name == "vortex_density":
                    value = xp.abs(_charge(observed, xp)).mean()
                elif name == "entropy_production":
                    value = entropy/kt
                elif name == "directed_energy":
                    value = model._torque(observed, xp, 0., energy=True)
                elif name == "column_x":
                    value = xp.cos(observed[:, 0]).mean()
                elif name == "column_y":
                    value = xp.sin(observed[:, 0]).mean()
                out[i//stride-1, j] = value
            entropy = 0.
    return theta, out, entropy
