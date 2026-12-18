"""Classical phase statistics and current counting on finite Markov chains."""
import numpy as np

from statphys import phase_factor, edge_characteristic


def paired_noise(times, amplitude, rate):
    """Telegraph and Gaussian OU phases for the same covariance a² exp(−2r|t|)."""
    if amplitude < 0 or rate <= 0:
        raise ValueError("expected nonnegative amplitude and positive switching rate")
    times = np.asarray(times, float)
    telegraph = phase_factor(times, [[0, rate], [rate, 0]], [-amplitude, amplitude])
    z = 2 * rate * times
    # z + exp(-z) - 1 loses precision at very short times.
    integral = np.where(z < 1e-4, z*z*(.5 - z/6 + z*z/24), z + np.expm1(-z))
    gaussian = np.exp(-(amplitude/(2*rate))**2 * integral)
    return telegraph.real, gaussian


def figure():
    import matplotlib.pyplot as plt
    from statphys import paper_legend, paper_style, panel_label, style_axes

    t = np.linspace(0., 6., 301)
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
        fig.subplots_adjust(left=.113, right=.98, top=.86, bottom=.32, wspace=.34)
        for ax, a, tag in zip(axes, (.6, 3.), "ab"):
            telegraph, gaussian = paired_noise(t, a, 1.)
            ax.axhline(0, color=".7", lw=.7, ls="--")
            ax.plot(t, telegraph, "o-", markevery=15, label="Telegraph", color="#C82423")
            ax.plot(t, gaussian, "--", lw=1.35, label="Gaussian OU", color="#2878B5")
            ax.set(xlim=(-.08, 6.08), xlabel=r"Time $rt$", ylabel=r"Phase factor $\mathrm{Re}\,W(t)$")
            ax.text(.93, .86, f"$a/r={a:g}$", ha="right", transform=ax.transAxes)
            panel_label(ax, tag)
            style_axes(ax)
        paper_legend(axes[0], shared=True, bbox_to_anchor=(.53, .018))
        fig.savefig("noise.pdf")
        fig.savefig("noise.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    ring = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
    eps = 1.e-5
    print("Mean net count in 3 time units", edge_characteristic(ring, 3., eps).imag/eps)
    at_one = paired_noise([1.], 3., 1.)
    print("Phase factors at rt=1", *(float(y[0]) for y in at_one))
    figure()
