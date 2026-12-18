"""Compare a reciprocal XY lattice and a directed cone under matched thermal noise."""
from pathlib import Path

import numpy as np

import statphys as sp


def compare(size=64, steps=4000, seed=104):
    models = (sp.XY((size, size)), sp.NonreciprocalXY((size, size), vision_angle=240))
    # The same CPU seed, grid and step count couple the two realizations.
    return [sp.Langevin(m, temperature=.42, dt=.015).run(steps, stride=20, seed=seed)
            for m in models]


def figure(runs):
    import matplotlib.pyplot as plt
    from statphys.visualization import plot_texture
    from statphys.plotting import COLORS

    labels = [r"Reciprocal XY", r"Vision cone  $240^\circ$"]
    with sp.paper_style():
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.9), layout="constrained",
                                 height_ratios=(1.22, 1))
        for i, (r, ax) in enumerate(zip(runs, axes[0])):
            plot_texture(r.final_angles, ax=ax, colorbar=False)
            ax.set_title(labels[i], pad=8)
            sp.panel_label(ax, "ab"[i], x=-.20, y=1.015)
        cb = fig.colorbar(axes[0, 0].images[0], ax=list(axes[0]), shrink=.86, pad=.02,
                          aspect=23)
        cb.set_ticks(np.arange(5)*np.pi/2, labels=[
            "0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        cb.ax.set_title(r"$\theta$", pad=8)
        for i, (key, ylabel) in enumerate((
                ("magnetization", r"Magnetization $m$"),
                ("vortex_density", r"Vortex density $\rho_v$"))):
            ax = axes[1, i]
            for j, r in enumerate(runs):
                ax.plot(r.t, r.series[key], color=COLORS[(2, 0)[j]], label=labels[j])
            ax.set(xlabel=r"Time $t$", ylabel=ylabel, xlim=(0, r.t[-1]))
            if i == 1:
                ax.set_yscale("log")
                sp.paper_legend(ax, loc="upper right")
            else:
                ax.set_ylim(bottom=0.)
            sp.style_axes(ax)
            sp.panel_label(ax, "cd"[i], x=-.20)
        return fig


if __name__ == "__main__":
    runs = compare()
    fig = figure(runs)
    for ext in ("pdf", "png"):
        fig.savefig(Path(f"vision_cone.{ext}"), dpi=240)
