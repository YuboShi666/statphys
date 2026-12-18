"""End-to-end timing including RNG and trajectory allocation."""
from statistics import median
from timeit import repeat

import numpy as np
from statphys import fast_langevin, underdamped


def bench(fn):
    fn()
    return median(repeat(fn, number=1, repeat=5))


for paths, steps in [(1, 20000), (1024, 2000)]:
    initial = 0. if paths == 1 else np.zeros(paths)
    args = dict(dt=.01, steps=steps, seed=17)
    base = bench(lambda: underdamped(lambda t, x: -x, initial, **args))
    for threads in ([1] if paths == 1 else [1, 4]):
        native = bench(lambda: fast_langevin("underdamped", initial, linear=-1,
                                             workers=threads, **args))
        print(f"{paths} x {steps}, {threads} threads: Python {base*1000:.3f} ms, "
              f"C++ {native*1000:.3f} ms, {base/native:.2f}x")
