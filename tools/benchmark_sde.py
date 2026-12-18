"""Time the native SDE kernels, ensemble reductions and causal memory integrator."""
from statistics import median
from time import perf_counter

import numpy as np

import statphys as sp


def measure(title, run):
    run()
    times = []
    for _ in range(5):
        start = perf_counter()
        result = run()
        times.append(perf_counter()-start)
    print(f"{title:30} {1000*median(times):8.2f} ms")
    return result


def benchmark():
    kw = dict(dt=.002, steps=2048, paths=1024, stride=64, seed=591)
    ref = measure("Milstein NumPy", lambda: sp.sde.solve(
        lambda x, t: x*(1.-x*x), lambda x, t: .4+.2*x, 0., method="milstein",
        diffusion_dx=.2, **kw))

    def scalar(workers):
        return sp.sde.polynomial([0., 1., 0., -1.], [.4, .2], 0.,
                                 method="milstein", workers=workers, **kw)

    a = measure("Milstein C++ 1 worker", lambda: scalar(1))
    b = measure("Milstein C++ 4 workers", lambda: scalar(4))
    np.testing.assert_array_equal(a.x, b.x)
    print("Final means with different generators", ref.x[-1].mean(), a.x[-1].mean())

    matrix = np.array([[-1., 1.4], [-.5, -.7]])
    diffusion = np.array([[.6, .1], [.2, .7]])
    initial = [1., 0.]
    ref = measure("Vector Euler NumPy", lambda: sp.sde.solve_vector(
        lambda x, t: x @ matrix.T, diffusion, initial, **kw))

    def vector(workers, store=True, method="euler"):
        return sp.sde.linear(matrix, diffusion, initial, method=method,
                             workers=workers, store=store, **kw)

    a = measure("Vector Euler C++ 1 worker", lambda: vector(1))
    b = measure("Vector Euler C++ 4 workers", lambda: vector(4))
    np.testing.assert_array_equal(a.x, b.x)
    print("Final means with different generators", ref.x[-1].mean(0), a.x[-1].mean(0))
    x = measure("Exact C++ 4 workers", lambda: vector(4, method="exact"))
    stats = measure("Exact online C++ 4 workers", lambda: vector(4, False, "exact"))
    np.testing.assert_allclose(stats.mean, x.x.mean(1), atol=2.e-14)
    np.testing.assert_allclose(stats.variance, x.x.var(1), atol=2.e-14)
    print("Returned bytes excluding time", x.x.nbytes, stats.mean.nbytes+stats.covariance.nbytes)

    def memory(method):
        return sp.gle.fractional(0., 0., 1., alpha=.65, dt=.04, paths=32,
                                 steps=4096, seed=872, method=method)

    direct = measure("Fractional GLE direct", lambda: memory("direct"))
    fft = measure("Fractional GLE FFT", lambda: memory("fft"))
    error = max(np.max(abs(direct.x-fft.x)), np.max(abs(direct.v-fft.v)))
    print(f"Maximum absolute GLE discrepancy {error:.3g}")
    np.testing.assert_allclose(direct.x, fft.x, atol=1.e-11)
    np.testing.assert_allclose(direct.v, fft.v, atol=1.e-11)


if __name__ == "__main__":
    benchmark()
