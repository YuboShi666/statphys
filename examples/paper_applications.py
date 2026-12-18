"""Reproduce the reference comparisons in the StatPhys Applications chapter."""
import argparse
import csv
from pathlib import Path

import numpy as np
import statphys as sp

REPLICAS = 16
ROOT_SEED = 40617
LAGS = (1, 2, 4, 6, 8, 10)


def critical_bond(side):
    """Exact critical bond mean on a periodic square, via Ferdinand and Fisher."""
    # At the critical point only the zero mode has a nonzero first
    # derivative. Work in log space to avoid overflow of the products.
    u = side*np.arcsinh(np.sin(np.pi*np.arange(2*side)/(2*side)))
    log_cosh = u + np.log1p(np.exp(-2*u))
    log_sinh = u[1:] + np.log(-np.expm1(-2*u[1:]))
    sectors = [log_cosh[1::2].sum(), log_sinh[::2].sum(), log_cosh[::2].sum()]
    ratio = np.exp(log_sinh[1::2].sum() - np.logaddexp.reduce(sectors))
    return 1/np.sqrt(2) + 2*ratio/side


def colloid(seed):
    """Planar active diffusion matched to the paper's projected MSD."""
    path = sp.active_particles(
        np.zeros((2048, 2)), kind="abp", speed=3.1, rate=2/3.9, diffusion=.31,
        dt=.02, steps=500, stride=50, seed=seed)
    return sp.msd(path.x)[list(LAGS)]


def ising(side, seed):
    """Nearest-neighbor spin correlation on a critical periodic square."""
    tc = 2/np.log1p(np.sqrt(2))
    rng = np.random.default_rng(seed)
    spins = rng.choice([-1, 1], size=(side, side))
    r = sp.sample_ising(spins, tc, samples=6000, burn_in=1000,
                        algorithm="wolff", seed=rng)
    return -r.energy.mean()/(2*side**2)


def motor(n, seed):
    """Net turns of a uniform unicycle with forward/backward rate ratio two."""
    forward = np.roll(np.eye(n), 1, axis=1)
    rates = 2*forward + forward.T
    turns = (forward-forward.T)/n
    path = sp.gillespie_ensemble(rates, 0, 40., paths=4096,
                                 increments=turns, seed=seed)
    x = path.observable
    return x.var(ddof=1)/x.mean()


def oscillator(step, seed):
    """Configuration variance for independent unit harmonic modes."""
    result = sp.fast_langevin(
        "underdamped", np.zeros(2048), linear=-1., gamma=1.,
        temperature=1., mass=1., dt=step, steps=400, stride=10, seed=seed)
    return np.mean(result.x[11:]**2)


def ring(step, seed):
    """Extension of harmonic sampling to an interacting pinned ring."""
    r = sp.coupled_langevin(sp.SpringNetwork.ring(pinning=1.), np.zeros(4096),
                            dt=step, steps=300, burn_in=100, stride=10, seed=seed)
    return r.moments["x2"].mean


def experiment():
    raw, rows = [], []
    def record(study, x, data, seeds, reference, kind):
        for i, (value, seed) in enumerate(zip(data, seeds)):
            raw.append((study, x, i, seed, value))
        mean = np.mean(data)
        sem = np.std(data, ddof=1)/np.sqrt(len(data))
        rows.append((study, x, mean, sem, reference, mean-reference, kind))

    def streams(group, point):
        root = np.random.SeedSequence([ROOT_SEED, group, point])
        return [int(child.generate_state(1, dtype=np.uint64)[0])
                for child in root.spawn(REPLICAS)]

    seeds = streams(0, 0)
    values = np.array([colloid(seed) for seed in seeds])
    for col, lag in enumerate(LAGS):
        u = 2*lag/3.9
        fit = 4*.31*lag + .5*(3.1*3.9)**2*(u+np.expm1(-u))
        record("howse", lag, values[:, col], seeds, fit, "Howse Eq. (1)")
    for side in (16, 32, 64):
        seeds = streams(1, side)
        record("wolff", side, [ising(side, s) for s in seeds], seeds,
               critical_bond(side), "Exact critical torus")
    for n in (3, 4, 6, 8):
        seeds = streams(2, n)
        record("barato", n, [motor(n, s) for s in seeds], seeds, 3/n, "Eq. 22 equality")
    for group, (key, fn, steps, ref, label) in enumerate([
            ("baoab", oscillator, [.25, .5, 1., 1.5], 1., "Table I"),
            ("ring", ring, [.1, .25, .5, .75], 1/np.sqrt(5), "Normal-mode extension")], 3):
        for i, step in enumerate(steps):
            seeds = streams(group, i)
            record(key, step, [fn(step, s) for s in seeds], seeds, ref, label)
    return raw, rows


def plot(directory, rows):
    from matplotlib import pyplot as plt

    axes = [
        ("howse", "Lag (s)", r"MSD ($\mathrm{\mu m}^2$)", "Eq. (1)"),
        ("wolff", "Side length", "Bond correlation", "Exact finite lattice"),
        ("barato", "Number of states", "Fano factor", "Eq. (22)"),
        ("baoab", "Time step", r"$\langle q^2\rangle$", "Table I"),
        ("ring", "Time step", r"$\langle x_i^2\rangle$", "Mode prediction"),
    ]
    for key, xlabel, ylabel, label in axes:
        rr = [r for r in rows if r[0] == key]
        x, y, err, ref = (np.array([r[j] for r in rr]) for j in (1, 2, 3, 4))
        with sp.paper_style():
            fig, ax = plt.subplots(figsize=(5.9, 3.35), layout="constrained")
            ax.plot(x, ref, color="#D7652F", marker="s", mfc="none", ms=6, lw=1.2, label=label)
            ax.errorbar(x, y, yerr=err, color="#3649AA", fmt="o", ms=4, capsize=3,
                        label=r"StatPhys $\pm$ SEM")
            ax.set(xlabel=xlabel, ylabel=ylabel, xticks=x)
            ax.ticklabel_format(style="plain", axis="y", useOffset=False)
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, fontsize=9)
            fig.savefig(directory/f"{key}.png", dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("comparisons"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples, summary = experiment()
    for filename, header, records in [
        ("replicas.csv", "study,parameter,replica,seed,value", samples),
        ("comparison.csv", "study,parameter,statphys,sem,reference,difference,source", summary)
    ]:
        with (args.out/filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(records)
    plot(args.out, summary)
