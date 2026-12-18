"""Time identical XY runs including RNG and sampling. Run from an installed build."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np

import statphys as sp


def benchmark(side=64, steps=400, repeats=5, *, angle=240., dt=.001, stride=10,
              initial="ordered", entropy=False):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    model = sp.NonreciprocalXY(size=(side, side), vision_angle=angle)
    names = ["magnetization", "vortex_density", "correlation"]
    if entropy:
        names.append("entropy_production")
    times = {}
    results = {}
    for backend in ("numpy", "cpu"):
        solve = sp.Langevin(model, dt=dt, temperature=.5, backend=backend)
        solve.run(stride, seed=0, stride=stride, observables=names)
        runs = []
        for _ in range(repeats):
            start = perf_counter()
            result = solve.run(steps, initial=initial, seed=43, stride=stride, observables=names)
            runs.append(perf_counter()-start)
        times[backend] = median(runs)
        results[backend] = result
        print(f"{backend:5} {times[backend]*1000:7.2f} ms   "
              f"{side**2*steps/times[backend]/1e6:6.2f} million site updates/s")
    a, b = results["cpu"], results["numpy"]
    err = np.max(np.abs(np.angle(np.exp(1j*(a.final_angles-b.final_angles)))))
    print(f"Max angular deviation {err:.3g} rad")
    for name in names:
        print(f"Max absolute deviation in {name} {np.max(abs(a.series[name]-b.series[name])):.3g}")
    print(f"Speedup {times['numpy']/times['cpu']:.2f}x")


if __name__ == "__main__":
    from statphys import _native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--steps", type=int, default=400, help="a multiple of stride")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--angle", type=float, default=240.)
    parser.add_argument("--dt", type=float, default=.001)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--initial", choices=("ordered", "random"), default="ordered")
    parser.add_argument("--entropy", action="store_true", help="also record the Euler path statistic")
    args = parser.parse_args()
    print(f"OpenMP compiled in: {_native.openmp}")
    benchmark(**vars(args))
