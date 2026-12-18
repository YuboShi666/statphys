"""Compare a hand-written time loop with a streamed nonreciprocal phase chain."""
import numpy as np

import statphys as sp


def torque(t, theta):
    return sp.interactions.phase_ring(theta, left=1.2, right=0.8)


def wrap(t, theta):
    return sp.boundary.periodic(theta, -np.pi, np.pi)


def order(t, theta):
    return sp.observables.phase_order(theta)


def compare(sites=4096, steps=400, dt=0.01, seed=42):
    initial = np.random.default_rng(7).uniform(-np.pi, np.pi, sites)
    amplitude = np.sqrt(2 * 0.5)
    bath = sp.noise.Wiener(seed)
    method = sp.integrators.EulerMaruyama()
    moments = sp.observables.OnlineMoments()
    theta = initial.copy()

    for i in range(steps):
        dw = bath.increment(dt, shape=theta.shape)
        theta = method.step(theta, drift=torque, diffusion=amplitude,
                            t=i*dt, dt=dt, dW=dw)
        theta = wrap((i+1)*dt, theta)
        moments.update(order((i+1)*dt, theta))

    result = method.run(torque, amplitude, initial, dt=dt, steps=steps,
                        after_step=wrap, seed=seed, observables={"order": order})
    np.testing.assert_array_equal(result.final_x, theta)
    np.testing.assert_allclose(result.moments["order"].mean, moments.mean)
    return result


if __name__ == "__main__":
    result = compare()
    print("Sites", result.final_x.size)
    print("Mean order over the simulated interval", result.moments["order"].mean)
