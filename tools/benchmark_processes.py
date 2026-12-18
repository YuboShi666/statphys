"""CPU timings and reference statistics for grid observations of stochastic processes."""
from statistics import median
from time import perf_counter

import numpy as np
from scipy.signal import lfilter

import statphys as sp


def measure(function, repeats=5):
    function()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        times.append(perf_counter()-start)
    return result, median(times)


def numpy_chain(P, steps, paths, seed):
    cdf = P.cumsum(axis=1)
    rng = np.random.default_rng(seed)
    x = np.zeros((steps+1, paths), dtype=np.int64)
    # Offsets turn one CDF per source state into a single sorted array.
    table = (cdf+np.arange(len(P))[:, None]).ravel()
    for i in range(steps):
        u = x[i]+rng.random(paths)
        x[i+1] = np.searchsorted(table, u, side="right") % len(P)
    return x


def numpy_events(steps, paths, dt, rate, seed, *, walk, decay):
    """Exact bin endpoint reference using conditional uniform event locations."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rate*dt, size=(paths, steps))
    bins = np.repeat(np.arange(counts.size), counts.ravel())
    # Time from each event to the right endpoint of its bin.
    residual = dt*rng.random(len(bins))
    if walk:
        # Earlier reversals have longer residual times. Sort within bins and
        # alternate the sign of the velocity changes in chronological order.
        residual = residual[np.lexsort((-residual, bins))]
        before = counts.cumsum(axis=1)-counts
        offsets = counts.ravel().cumsum()-counts.ravel()
        ordinal = np.arange(len(bins))-offsets[bins]
        weights = residual*(1-2*(ordinal % 2))
        lost = np.bincount(bins, weights, minlength=counts.size).reshape(counts.shape)
        velocity = rng.choice([-1., 1.], size=(paths, 1))*(1-2*(before % 2))
        values = np.cumsum(velocity*(dt-2*lost), axis=1)
    else:
        pulses = np.bincount(bins, np.exp(-decay*residual), minlength=counts.size)
        values = lfilter([1.], [1., -np.exp(-decay*dt)], pulses.reshape(counts.shape))
    out = np.empty((steps+1, paths))
    out[0] = 0.
    out[1:] = values.T
    return out


def benchmark_events():
    steps, paths, dt, rate, decay = 512, 2048, .04, 2.5, .8
    end = steps*dt
    for walk in (True, False):
        if walk:
            label = "walk MSD"
            expected = (end+np.expm1(-2*rate*end)/(2*rate))/rate

            def native():
                return sp.telegraph_walk(steps, paths=paths, dt=dt, rate=rate, seed=42).x
        else:
            label = "shot mean"
            expected = -rate*np.expm1(-decay*end)/decay

            def native():
                return sp.shot_noise(steps+1, paths=paths, dt=dt, rate=rate, decay=decay, seed=42)

        def reference():
            return numpy_events(steps, paths, dt, rate, 42, walk=walk, decay=decay)

        for name, fn in (("NumPy", reference), ("C++", native)):
            x, seconds = measure(fn)
            statistic = x[-1]**2 if walk else x[-1]
            sem = statistic.std(ddof=1)/np.sqrt(paths)
            print(f"{name:6s} {label} {seconds*1e3:7.2f} ms, "
                  f"{statistic.mean():.4f} +/- {sem:.4f}, exact {expected:.4f}")


def benchmark():
    P = np.array([[.75,.25,0.], [.15,.55,.3], [.1,.1,.8]])
    steps, paths = 20000, 128
    invariant = np.linalg.solve(P.T-np.eye(3)+np.ones((3, 3)), np.ones(3))
    for label, fn in (
        ("NumPy", lambda: numpy_chain(P, steps, paths, 42)),
        ("C++", lambda: sp.markov_chain(P, 0, steps=steps, paths=paths, seed=42).x),
    ):
        x, seconds = measure(fn)
        occupation = np.bincount(x[100:].ravel())/x[100:].size
        print(f"{label:6s} chain {seconds*1e3:7.2f} ms, {steps*paths/seconds/1e6:5.1f} M steps/s, "
              f"occupation error {np.max(abs(occupation-invariant)):.4g}")

    benchmark_events()

    for method in ("dense", "fft"):
        def generate():
            plan = sp.GaussianNoise(512, dt=.05, covariance=lambda lag: np.exp(-lag),
                                    method=method)
            return plan.sample(256, seed=42)

        x, seconds = measure(generate)
        print(f"{method:6s} covariance setup and draw {seconds*1e3:7.2f} ms, "
              f"second moment {np.mean(x*x):.4f}")


if __name__ == "__main__":
    benchmark()
