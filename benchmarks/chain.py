"""Compare two BAOAB backends on the same periodic thermal chain."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import statphys as sp


def run(sites, repeats, seed):
    network = sp.SpringNetwork.ring(coupling=1., pinning=1.)
    initial = np.zeros(sites)
    settings = dict(dt=.02, temperature=1., steps=500, burn_in=500, stride=50, seed=seed)

    def measure(backend):
        start = perf_counter()
        result = sp.coupled_langevin(network, initial, backend=backend, **settings)
        return result, perf_counter()-start

    times = {"cpu": [], "numpy": []}
    # One untimed call per backend. Alternate timing order to reduce drift.
    for backend in times:
        measure(backend)
    for i in range(repeats):
        runs = {}
        for backend in list(times)[::1 if i % 2 == 0 else -1]:
            runs[backend], elapsed = measure(backend)
            times[backend].append(elapsed)
        cpu, reference = runs["cpu"], runs["numpy"]
        for attr in ("final_x", "final_v"):
            np.testing.assert_allclose(getattr(cpu, attr), getattr(reference, attr),
                                       atol=1e-11, rtol=1e-11)
        for key in ("x2", "v2"):
            np.testing.assert_allclose(cpu.moments[key].mean, reference.moments[key].mean,
                                       atol=1e-11, rtol=1e-11)
    error = max(float(np.max(np.abs(getattr(cpu, k)-getattr(reference, k))))
                for k in ("final_x", "final_v"))
    return dict(sites=sites, parameters=settings, seconds=times,
                speedup=median(times["numpy"])/median(times["cpu"]),
                max_abs_state_difference=error,
                moments={k: float(cpu.moments[k].mean) for k in ("x2", "v2")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", nargs="+", type=int, default=[4096, 65536])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.sites) < 3 or args.repeats < 1:
        parser.error("Use at least three sites and a positive repeat count.")
    info = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if info.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    payload = dict(statphys=sp.__version__, python=platform.python_version(),
                   numpy=np.__version__, scipy=scipy.__version__, cpu=cpu,
                   platform=platform.system(), machine=platform.machine(),
                   threads={k: os.environ.get(k) for k in (
                       "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                   runs=[run(n, args.repeats, args.seed) for n in args.sites])
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+"\n", encoding="utf-8")
    print(text)
