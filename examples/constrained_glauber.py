"""Scaled Fig. 3 comparison from Shi et al., Nature Physics 22 (2026), doi:10.1038/s41567-026-03317-0.

Run without arguments for a short smoke test. For the teaching data use
python examples/constrained_glauber.py --study --workers 3
The ordered initial state and lengths of the runs matter. Do not use these
small lattices to estimate the thermodynamic critical temperature.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import statphys as sp


METHODS = ("constrained", "langevin", "selfish")
GRID = np.linspace(.1, 1.2, 60)
INDICES = (10, 21, 27, 30, 32, 34, 35, 36, 37, 38, 39, 40, 41, 43, 47, 53)


def run(point, *, seed, selfish_warmup=25):
    """Return one replica's moments over the last observation window."""
    method, temperature, side = point
    model = sp.NonreciprocalXY((side, side), vision_angle=306)
    n = side**2
    if method == "constrained":
        # 200 L^4 single-site attempts, observing the last 50 L^4.
        result = sp.constrained_glauber(
            model, temperature, delta=.1, burn_in=150*n, sweeps=50*n, seed=seed)
    elif method == "langevin":
        result = sp.Langevin(model, temperature=temperature, dt=.01).run(
            steps=50*n, burn_in=50*n, initial="ordered", seed=seed,
            observables=("magnetization", "directed_energy"))
    elif method == "selfish":
        # Teaching control with full-circle proposals and 25 L^2 saved sweeps.
        result = sp.cone_monte_carlo(
            model, temperature, rule="selfish", diff_max=np.pi, seed=seed,
            burn_in=selfish_warmup*n*n, steps=25*n*n, stride=n)
    else:
        raise ValueError("unknown update rule")
    m = result.moments["magnetization"]
    energy = result.moments["directed_energy"]
    split = result.series["magnetization"].reshape(2, -1)
    return dict(m=m.mean, m_var=m.variance, energy=energy.mean, energy_var=energy.variance,
                drift=split[1].mean()-split[0].mean())


def summarize(group):
    """Pool equal-length windows, including the variance between replica means."""
    method, temperature, side = group.point
    x = group.samples
    m_var = x["m_var"].mean()+x["m"].var()
    e_var = x["energy_var"].mean()+x["energy"].var()
    return dict(method=method, temperature=temperature, side=side,
                replicas=len(group.seeds), m=group.mean["m"], m_sd=np.sqrt(m_var),
                m_sem=group.sem["m"], cv=e_var/(side*temperature)**2,
                drift=group.mean["drift"], drift_sem=group.sem["drift"])


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_groups(groups, out, *, check_warmup=False, workers=1):
    """Preserve every baseline run, plus an optional cold-point diagnostic."""
    labeled = [("baseline", g) for g in groups]
    if check_warmup:
        from concurrent.futures import ThreadPoolExecutor

        cold = min((g for g in groups if g.point[0] == "selfish"), key=lambda g: g.point[1])

        def repeat(seed):
            return run(cold.point, seed=seed, selfish_warmup=250)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(repeat, cold.seeds))
        samples = {k: np.array([r[k] for r in results]) for k in cold.samples}
        labeled.append(("long", sp.ReplicaSummary(cold.point, cold.seeds, samples)))
    rows = [dict(window=label, **summarize(g)) for label, g in labeled]
    raw = []
    for label, group in labeled:
        method, temperature, side = group.point
        for i, seed in enumerate(group.seeds):
            raw.append(dict(window=label, method=method, temperature=temperature, side=side,
                            seed=seed, **{k: v[i] for k, v in group.samples.items()}))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"glauber_replicas.csv", raw)
    write_csv(out/"glauber.csv", rows)
    return rows


def scan(side, indices, replicas, workers, out, *, check_warmup=False):
    grid = [(method, GRID[i], side) for i in indices for method in METHODS]
    groups = sp.replica_scan(run, grid, replicas=replicas, workers=workers, seed=250505246)
    return save_groups(groups, out, check_warmup=check_warmup, workers=workers)


def compare(out, reference):
    """Redraw both panels from a simulation summary and digitized Fig. 3 values."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def read(path):
        with path.open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    # A longer warm-up replaces the cold control in the plot only.
    rows = read(out/"glauber.csv")
    longer = {(r["method"], r["temperature"]) for r in rows if r["window"] == "long"}
    data = [r for r in rows if r["window"] == "long" or
            (r["method"], r["temperature"]) not in longer]
    fig3 = read(reference)
    side = int(data[0]["side"])
    styles = (("Constrained", "#2878B5", "o"), ("Langevin", "#C82423", "s"),
              ("Selfish", "#229364", "^"))
    with sp.paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.65))
        fig.subplots_adjust(left=.085, right=.977, top=.83, bottom=.2, wspace=.29)
        for ax, key, label in zip(axes, ("m", "cv"), (r"Magnetization $\langle m\rangle$",
                                                      r"Energy fluctuations $C_v$")):
            for method, (_, color, mark) in zip(METHODS, styles):
                saved = sorted((r for r in data if r["method"] == method),
                               key=lambda r: float(r["temperature"]))
                x = [float(r["temperature"]) for r in saved]
                y = [float(r[key]) for r in saved]
                ref = [r for r in fig3 if r["method"] == method]
                ax.plot([float(r["temperature"]) for r in ref], [float(r[key]) for r in ref],
                        color=color, lw=1.2, ls="--", alpha=.85)
                err = [float(r["m_sd"]) for r in saved] if key == "m" else None
                ax.errorbar(x, y, yerr=err, color=color, marker=mark, lw=1.15, ms=4.3,
                            elinewidth=.85, capsize=1.5, markerfacecolor="white")
            ax.set(xlabel=r"Temperature $T/J$", ylabel=label, xlim=(.25, 1.12),
                   xticks=[.3, .5, .7, .9, 1.1], ylim=(0, 1.05 if key == "m" else None))
            sp.visualization.style_axes(ax)
        handles = [Line2D([], [], color=c, marker=m, mfc="white", label=t)
                   for t, c, m in styles]
        handles += [Line2D([], [], color=".2", ls=ls, label=t)
                    for ls, t in (("-", f"StatPhys $L={side}$"), ("--", "Fig. 3 $L=100$"))]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, labelcolor="black",
                   handlelength=1.7, columnspacing=1.3, fontsize=10)
        fig.savefig(out/"glauber.png", dpi=240, bbox_inches="tight")
        plt.close(fig)
    if longer:
        warmup_plot(out, fig3)


def warmup_plot(out, fig3):
    """Show both observation windows for the same eight cold control seeds."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    def read(name):
        with (out/name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    rows = read("glauber.csv")
    late = next(r for r in rows if r["window"] == "long")

    def cold(r):
        return r["method"] == late["method"] and r["temperature"] == late["temperature"]

    early = next(r for r in rows if cold(r) and r["window"] == "baseline")
    paper = next(r for r in fig3 if cold(r))
    runs = {(r["window"], r["seed"]): float(r["m"])
            for r in read("glauber_replicas.csv") if cold(r)}
    seeds = [seed for window, seed in runs if window == "baseline"]
    # Spread overlapping paired trajectories horizontally by the same offset at both ends.
    shift = np.linspace(-.07, .07, len(seeds))
    n = int(late["side"])**2
    with sp.paper_style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.6))
        fig.subplots_adjust(left=.095, right=.974, top=.83, bottom=.2, wspace=.33)
        for ax, key, label in ((left, "m", "Mean magnetization"),
                               (right, "cv", r"Pooled $C_v$")):
            ax.axhline(float(paper[key]), ls="--", color=".32", lw=1.15)
            ax.set(xlim=(-.32, 1.32), xticks=[0, 1], ylabel=label, xlabel="Warm-up sweeps")
            ax.set_xticklabels([f"{25*n:,}", f"{250*n:,}"])
            sp.visualization.style_axes(ax)
            ax.xaxis.set_minor_locator(NullLocator())
        for dx, seed in zip(shift, seeds):
            y = [runs["baseline", seed], runs["long", seed]]
            left.plot([dx, 1+dx], y, color="#168360", alpha=.8, lw=1.05, marker="o", ms=4)
        left.set_ylim(.71, 1.025)
        left.text(.5, .74, f"{len(seeds)} paired seeds", ha="center", fontsize=10)
        cv = [float(r["cv"]) for r in (early, late)]
        right.bar([0, 1], cv, width=.46, color=["#e19b55", "#168360"], zorder=2)
        right.set_ylim(0, 1.25*max(cv+[float(paper["cv"])]))
        for i, value in enumerate(cv):
            right.annotate(f"{value:.4g}", (i, value), xytext=(0, 5),
                           textcoords="offset points", ha="center")
        fig.suptitle(f"Selfish Glauber  $T/J={float(late['temperature']):.4f}$, "
                     f"$L={int(late['side'])}$     /     Dashed lines from Fig. 3, $L=100$", y=.97)
        fig.savefig(out/"glauber_warmup.png", dpi=240, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="store_true", help="Run the full teaching grid")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("glauber-results"))
    parser.add_argument("--reference", type=Path, help="Overlay the digitized glauber_fig3.csv")
    parser.add_argument("--redraw", action="store_true", help="Use the existing summary in --out")
    args = parser.parse_args()
    if args.redraw:
        if not args.reference:
            parser.error("--redraw needs --reference")
        compare(args.out, args.reference)
        raise SystemExit
    setup = (20, INDICES, 8) if args.study else (6, (21, 37, 53), 2)
    for row in scan(*setup, args.workers, args.out, check_warmup=args.study):
        print("{window:8} {method:12} T={temperature:.4f} m={m:.4f} SEM={m_sem:.4f} Cv={cv:.3f}".format(**row))
    if args.reference:
        compare(args.out, args.reference)
