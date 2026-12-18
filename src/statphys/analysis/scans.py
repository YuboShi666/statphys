"""Ordered parameter and replica scans with independent random seeds."""
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from operator import index

import numpy as np

from ..core import integer
from ..ising import block_sem, sample_ising
from ..random import spawn_seeds
from .series import _series, binder_cumulant


def parameter_scan(function, values, *, workers=1, seed=None):
    """Map function(value, seed=integer) in order, with independent child seeds."""
    values, workers = list(values), index(workers)
    if workers < 1 or not values:
        raise ValueError("expected positive workers and a nonempty grid")
    seeds = spawn_seeds(len(values), seed=seed)

    def run(i):
        return function(values[i], seed=seeds[i])

    if workers == 1:
        return [run(i) for i in range(len(values))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, range(len(values))))


@dataclass(frozen=True)
class ReplicaSummary:
    """Independent runs at one grid point. Axis zero of each sample array is replica."""

    point: object
    seeds: tuple[int, ...]
    samples: dict[str, np.ndarray]

    @property
    def mean(self):
        """Equally weighted averages across replicas."""
        return {name: x.mean(axis=0) for name, x in self.samples.items()}

    @property
    def sem(self):
        """Standard errors from between-replica variation, separately per component."""
        return {name: x.std(axis=0, ddof=1)/np.sqrt(len(x)) for name, x in self.samples.items()}


def replica_scan(function, values, *, replicas, workers=1, seed=None):
    """Map function(point, seed=integer) over independent replicas of each point.

    Return a list of ReplicaSummary objects in grid order. The function returns
    a nonempty mapping of names to finite real scalars or arrays, with matching
    shapes across replicas at each point. Pass compact per-run statistics.
    A fixed grid, replica count and root seed give worker-independent streams.
    """
    n = integer(replicas, "replicas", 2)
    grid = list(values)
    workers = integer(workers, "workers")

    def run(point, *, seed):
        data = function(point, seed=seed)
        if not isinstance(data, Mapping) or not data:
            raise ValueError("a replica must return named observations")
        record = {}
        for name, value in data.items():
            x = np.asarray(value)
            if (not isinstance(name, str) or not name or not x.size or
                    x.dtype.kind not in "iuf"):
                raise ValueError("expected finite real observations with nonempty names")
            record[name] = x.astype(float, copy=True)
            if not np.isfinite(record[name]).all():
                raise ValueError("replica values must fit in float64")
        return seed, record

    tasks = (point for point in grid for _ in range(n))
    rows = parameter_scan(run, tasks, workers=workers, seed=seed)
    results = []
    for i, point in enumerate(grid):
        seeds, records = zip(*rows[i*n:(i+1)*n])
        keys = records[0].keys()
        if any(record.keys() != keys for record in records):
            raise ValueError("replicas at a point must return matching names")
        samples = {k: np.stack([r[k] for r in records]) for k in keys}
        results.append(ReplicaSummary(point, seeds, samples))
    return results


def ising_scan(size, temperatures, *, samples=2000, burn_in=500, interval=1,
               block_size=100, workers=1, seed=None, **physics):
    """Independent square periodic lattices. Return a NumPy structured array."""
    size = index(size)
    t = _series(temperatures)
    if size < 2 or (t <= 0).any():
        raise ValueError("positive temperatures and side length >= 2 required")
    if block_size < 1 or samples % block_size or samples < 2*block_size:
        raise ValueError("use at least two equal complete blocks")

    def point(temp, seed):
        rng = np.random.default_rng(seed)
        spins = rng.choice([-1, 1], size=(size, size))
        run = sample_ising(spins, temp, samples=samples, burn_in=burn_in,
                           interval=interval, seed=rng, **physics)
        m = run.magnetization / spins.size
        u = run.energy / spins.size
        return (temp, u.mean(), block_sem(u, block_size), abs(m).mean(),
                run.heat_capacity_per_spin, run.susceptibility_per_spin,
                binder_cumulant(m) if m.any() else np.nan)

    fields = "temperature energy energy_sem abs_m heat_capacity susceptibility binder"
    return np.array(parameter_scan(point, t, workers=workers, seed=seed),
                    dtype=[(name, float) for name in fields.split()])
