"""Publication-style Matplotlib figures."""
from .plotting import paper_style, style_axes, panel_label, paper_legend, plot_scan

__all__ = ["paper_style", "style_axes", "panel_label", "paper_legend", "plot_scan"]


def plot_texture(angles, *, ax=None, spacing=4, colorbar=True):
    """Draw XY orientation with a cyclic color scale and subsampled spin arrows."""
    import matplotlib.pyplot as plt
    import numpy as np
    from ..core import integer
    from ..observables.angles import _angles

    theta = _angles(angles)
    spacing = integer(spacing, "spacing")
    with paper_style():
        if ax is None:
            _, ax = plt.subplots(figsize=(4., 3.5), layout="constrained")
        image = ax.imshow(theta, origin="upper", interpolation="nearest",
                          cmap="twilight_shifted", vmin=0, vmax=2*np.pi)
        i, j = np.mgrid[spacing//2:theta.shape[0]:spacing, spacing//2:theta.shape[1]:spacing]
        # Display-space arrows keep positive sine pointing north on a matrix image.
        t = theta[i, j]
        arrows = ax.quiver(j, i, np.cos(t), np.sin(t), pivot="mid", angles="uv",
                           scale_units="x", scale=1.3/spacing, width=.0048,
                           color="white", edgecolor="#1a1d26", linewidth=.25)
        arrows.set_rasterized(True)
        ax.set(xticks=[], yticks=[])
        if colorbar:
            cb = ax.figure.colorbar(image, ax=ax, shrink=.83, pad=.035)
            cb.set_ticks([0, np.pi, 2*np.pi], labels=["0", r"$\pi$", r"$2\pi$"])
            cb.set_label(r"Angle $\theta$")
        return ax


__all__ += ["plot_texture"]
