"""Compare event simulation costs for fixed physical horizons on one CPU host."""
from math import exp, expm1, log1p
from statistics import median
from time import perf_counter

import numpy as np

import statphys as sp


def measure(label, run):
    run()
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        count, statistic = run()
        elapsed.append(perf_counter()-start)
    seconds = median(elapsed)
    print(f"{label:29} {seconds*1000:8.3f} ms  {count/seconds/1e6:7.3f} M events/s"
          f"  statistic {statistic:.6g}")


def affine(native):
    rates = sp.AffineRates([0., 0.], [[.5, 0.], [0., 1.]])
    fn = rates if native else lambda x: rates(x)
    path = sp.jump_process([30, 0], [[-1, 1], [1, -1]], fn, 500., seed=123)
    return len(path.channels), path.time_average()[0]


def ring(workers):
    rates = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
    g = rates-rates.T
    paths, end = 2048, 100.
    if workers:
        a = sp.gillespie_ensemble(rates, 0, end, paths=paths, increments=g,
                                  seed=12, workers=workers)
        assert np.allclose(a.dwell.sum(1), end)
        return a.events.sum(), a.current.mean()
    rng = np.random.default_rng(12)
    total = count = 0
    dwell = np.zeros((paths, 3))
    for i in range(paths):
        path = sp.gillespie(rates, 0, end, seed=rng)
        total += g[path.states[:-1], path.states[1:]].sum()
        count += len(path.t)-1
        dwell[i] = path.occupation()*end
    assert np.allclose(dwell.sum(1), end)
    return count, total/(paths*end)


def scalar_hawkes(native):
    end, base, beta, a = 5000., 2., 1.5, .5
    if native:
        path = sp.hawkes(end, baseline=base, branching=a, decay=beta, seed=51)
    else:
        rng = np.random.default_rng(51)
        times, intensities, waits = [], [], []
        t = z = 0.
        while True:
            dt = rng.exponential()/base
            if z:
                q = beta*rng.exponential()/z
                if q < 1.:
                    dt = min(dt, -log1p(-q)/beta)
            h = min(end-t, dt)
            area = base*h+z*(-expm1(-beta*h))/beta
            if dt > end-t:
                break
            t += dt
            z *= exp(-beta*dt)
            times.append(t)
            intensities.append(base+z)
            waits.append(area)
            z += a*beta
        path = sp.HawkesPath(np.array(times), np.zeros(len(times), dtype=np.int64),
                             np.array(intensities), np.array(waits), area, end, 1)
    return len(path.t), path.compensator/end


if __name__ == "__main__":
    measure("Affine Python callback", lambda: affine(False))
    measure("Affine C++", lambda: affine(True))
    measure("Ring individual C++ paths", lambda: ring(0))
    measure("Ring batch 1 worker", lambda: ring(1))
    measure("Ring batch 4 workers", lambda: ring(4))
    measure("Hawkes Python", lambda: scalar_hawkes(False))
    measure("Hawkes C++", lambda: scalar_hawkes(True))
