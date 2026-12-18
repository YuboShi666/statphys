"""Compare CPU paths for a stochastic double-well chain. Install statphys[jit]."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np
import statphys as sp


def force(t, x):
    return x - x**3 + 0.2 * (np.roll(x, 1) + np.roll(x, -1) - 2*x)


def simulate(x0, steps, backend, driver="solve"):
    dt, temperature, seed = .001, .5, 42
    amplitude = np.sqrt(2 * temperature)
    if driver == "solve":
        result = sp.solve(force, amplitude, x0, dt=dt, steps=steps, seed=seed,
                          backend=backend)
        return result.final_x
    if driver == "step":
        noise = sp.noise.Wiener(seed)
        method = sp.integrators.EulerMaruyama()
        x = x0.copy()
        for i in range(steps):
            x = method.step(x, drift=force, diffusion=amplitude, t=i*dt, dt=dt,
                            dW=noise.increment(dt, x.shape), backend=backend)
        return x
    result = sp.coupled_langevin(force, x0, dt=dt, steps=steps, temperature=temperature,
                                  mode=driver, stride=steps, observables={}, seed=seed,
                                  backend=backend)
    return result.final_x


def compare(sites, steps, repeats, driver):
    """Time seeded solves with noise generation. Compare positions outside the timer."""
    if min(sites, steps, repeats) < 1:
        raise ValueError("sites, steps and repeats must be positive")
    x0 = np.zeros(sites)

    def timed(backend):
        start = perf_counter()
        state = simulate(x0, steps, backend, driver)
        return state, perf_counter() - start

    cold, first = timed("numba")
    print(f"{driver}   sites={sites:,}   steps={steps:,}   repeats={repeats}")
    print(f"First Numba run including compilation    {first:.6f} s")
    timings = {"numpy": [], "numba": []}
    for i in range(repeats):
        for backend in (("numpy", "numba") if i % 2 == 0 else ("numba", "numpy")):
            state, elapsed = timed(backend)
            np.testing.assert_allclose(state, cold, rtol=1e-12, atol=1e-12)
            if backend == "numpy":
                error = np.max(np.abs(state - cold))
            timings[backend].append(elapsed)
    base, warm = median(timings["numpy"]), median(timings["numba"])
    print(f"Median NumPy                           {base:.6f} s")
    print(f"Median warm Numba                      {warm:.6f} s")
    print(f"Warm speedup                           {base/warm:.2f}x")
    print(f"Maximum absolute position difference   {error:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--driver", choices=("solve", "step", "overdamped", "underdamped"),
                        default="solve")
    compare(**vars(parser.parse_args()))
