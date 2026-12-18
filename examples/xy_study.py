"""Small StatPhys teaching experiment based on the vision-cone XY model.

Model background: Loos et al. (2023), doi:10.1103/PhysRevLett.130.198301.
The grid, windows and seeds below are illustrative choices by StatPhys.
No measurement files are required. Run with python examples/xy_study.py.
"""
import numpy as np
import statphys as sp


def measure(point, *, seed):
    angle, dt, initial = point
    model = sp.NonreciprocalXY((16, 16), vision_angle=angle)
    solver = sp.Langevin(model, temperature=.5, dt=dt)
    # Discard t in [0, 2], then collect the two intervals (2, 4] and (4, 6].
    r = solver.run(round(4/dt), burn_in=round(2/dt), initial=initial,
                   stride=round(.1/dt), block_samples=20, seed=seed,
                   observables=("magnetization", "vortex_density", "entropy_production"),
                   store=False)
    return r.block_means


def study(replicas=6, workers=1):
    grid = [(angle, dt, initial) for angle in (240, 360)
            for dt in (.01, .005) for initial in ("ordered", "random")]
    return sp.replica_scan(measure, grid, replicas=replicas, workers=workers, seed=402)


def summary(samples):
    """One row per independent trajectory. Keep the two windows paired."""
    early, late = samples.T
    change = late - early
    def sem(x):
        return x.std(ddof=1)/np.sqrt(len(x))
    return late.mean(), sem(late), change.mean(), sem(change)


if __name__ == "__main__":
    print("angle dt start observable late SEM change paired_SEM")
    for row in study():
        for key, values in row.samples.items():
            print(*row.point, key, *(f"{v:.5f}" for v in summary(values)))
