"""Generate a square-lattice Ising scan, a vector PDF and a PNG preview."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, MultipleLocator

from statphys import crossings, ising_scan, panel_label, paper_legend, paper_style, plot_scan


def figure(scans):
    """Render previously calculated scans without running the sampler again."""
    tc = 2/np.log1p(np.sqrt(2))
    with paper_style():
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.75), sharex=True)
        fig.subplots_adjust(left=.112, right=.978, top=.928, bottom=.195,
                            wspace=.35, hspace=.32)
        names = ["abs_m", "heat_capacity", "energy", "binder"]
        units = [None, r"Specific heat $C_v/(Nk_{\mathrm{B}})$",
                 r"Energy $\langle E\rangle/(NJ)$", None]
        for i, (ax, name, ylabel) in enumerate(zip(axes.flat, names, units)):
            for size, data in scans.items():
                plot_scan(data, name, ax=ax, label=f"$L={size}$", legend=False,
                          error="energy_sem" if name == "energy" else None,
                          ylabel=ylabel, xlabel=r"Temperature $T$  $(J/k_{\mathrm{B}})$" if i >= 2 else "")
            ax.axvline(tc, ls=(0, (4, 2.5)), lw=.95, color="#777777", zorder=0,
                       label=r"$T_c^{\infty}=2.269\,J/k_{\mathrm{B}}$")
            ax.xaxis.set_major_locator(MultipleLocator(.2))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.margins(x=.045, y=.08)
            panel_label(ax, "abcd"[i])
        paper_legend(axes[0, 0], shared=True, bbox_to_anchor=(.53, .012))
        fig.savefig("ising.pdf")
        fig.savefig("ising.png", dpi=300)
        return fig


if __name__ == "__main__":
    temperatures = np.linspace(1.95, 2.65, 15)
    scans = {}
    for size in (8, 16, 24):
        data = ising_scan(size, temperatures, samples=8000, burn_in=500,
                          algorithm="wolff", block_size=200, workers=4, seed=900+size)
        np.savetxt(f"ising-{size}.csv", data, delimiter=",",
                   header=",".join(data.dtype.names), comments="")
        scans[size] = data
    plt.close(figure(scans))
    print("L=16,24 Binder crossings", crossings(
        temperatures, scans[16]["binder"], scans[24]["binder"]))
    print("Infinite-lattice reference", 2/np.log1p(np.sqrt(2)))
