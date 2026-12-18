"""Publication figures. Matplotlib stays optional until the first plotting call."""
from contextlib import contextmanager

COLORS = ("#C82423", "#6BBE92", "#2878B5", "#F8AC8C", "#7D2E8F", "#6FB6D9")
MARKERS = ("o", "s", "^", "D", "v", "P")
LABELS = {
    "energy": r"Energy $\langle E\rangle/N$",
    "energy_sem": r"Standard error $\sigma_{\bar e}$",
    "abs_m": r"Magnetization $\langle |m|\rangle$",
    "heat_capacity": r"Specific heat $C_v/N$",
    "susceptibility": r"Susceptibility $\chi/N$",
    "binder": r"Binder cumulant $U_4$",
}


@contextmanager
def paper_style():
    """Local paper defaults for ordinary Matplotlib calls and vector exports."""
    import matplotlib as mpl
    with mpl.rc_context({
        "font.family": "cmr10", "font.size": 11, "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "axes.linewidth": 1., "axes.labelsize": 12, "axes.grid": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "lines.linewidth": 1.1, "lines.markersize": 4, "lines.markerfacecolor": "white",
        "legend.fontsize": 10, "legend.framealpha": 1., "legend.labelcolor": "linecolor",
        "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }):
        yield


def _font(text, size):
    text.set_fontfamily("cmr10")
    text.set_math_fontfamily("cm")
    text.set_fontsize(size)
    return text


def style_axes(ax):
    """Apply the boxed axes and tick typography to one existing panel."""
    from matplotlib.ticker import AutoMinorLocator, NullLocator, ScalarFormatter
    ax.set_facecolor("white")
    ax.grid(False, which="both")
    for spine in ax.spines.values():
        spine.set(visible=True, linewidth=1., color="black")
    ax.tick_params(which="both", direction="in", colors="black", top=False, right=False)
    ax.tick_params(which="major", length=4, width=1., pad=3)
    ax.tick_params(which="minor", length=2.2, width=.8)
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "linear" and isinstance(axis.get_minor_locator(), NullLocator):
            axis.set_minor_locator(AutoMinorLocator())
        fmt = axis.get_major_formatter()
        if isinstance(fmt, ScalarFormatter):
            fmt.set_useMathText(True)
        _font(axis.label, 12)
        _font(axis.get_offset_text(), 10)
        for text in axis.get_ticklabels():
            _font(text, 10.5)
    return ax


def panel_label(ax, letter, *, x=-.20, y=1.04):
    """Place a lowercase panel tag in axes coordinates."""
    return _font(ax.text(x, y, f"({letter})", transform=ax.transAxes,
                         ha="left", va="bottom", clip_on=False, color="black"), 13)


def paper_legend(ax, *, shared=False, ncol=None, **kwargs):
    """Collect unique series labels and color their text to match the data."""
    from matplotlib.container import ErrorbarContainer
    owner = ax.figure if shared else ax
    entries = {}
    for panel in (owner.axes if shared else [ax]):
        for h, label in zip(*panel.get_legend_handles_labels()):
            if isinstance(h, ErrorbarContainer) and h.lines[0] is not None:
                h = h.lines[0]
            entries.setdefault(label, h)
    if not entries:
        return None
    options = dict(loc="lower center" if shared else "best",
                   ncol=ncol or (len(entries) if shared else 1),
                   frameon=True, fancybox=True, framealpha=1, facecolor="white",
                   edgecolor="#CACACA", handlelength=1.5, handletextpad=.45,
                   columnspacing=1.45, borderpad=.32, labelspacing=.3,
                   labelcolor="linecolor", prop={"family": "cmr10", "size": 10.5})
    options.update(kwargs)
    legend = owner.legend(list(entries.values()), list(entries), **options)
    legend.get_frame().set_linewidth(.65)
    for text in legend.get_texts():
        text.set_math_fontfamily("cm")
    return legend


def plot_scan(data, observable, *, error=None, ax=None, label=None,
              legend=True, color=None, marker=None, xlabel="Temperature $T$",
              ylabel=None, **kwargs):
    """Plot one series and optional errors, returning an editable Matplotlib Axes."""
    import matplotlib.pyplot as plt
    from matplotlib.container import ErrorbarContainer
    with paper_style():
        if ax is None:
            _, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
        i = sum(isinstance(c, ErrorbarContainer) for c in ax.containers)
        style = dict(color=COLORS[i % len(COLORS)] if color is None else color,
                     marker=MARKERS[i % len(MARKERS)] if marker is None else marker,
                     markerfacecolor="white", markeredgewidth=.9, linewidth=1.15,
                     markersize=4.1, capsize=0, elinewidth=.9, linestyle="-")
        style.update(kwargs)
        ax.errorbar(data["temperature"], data[observable], label=label,
                    yerr=None if error is None else data[error], **style)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel if ylabel is not None else
                      LABELS.get(observable, observable.replace("_", " ").capitalize()))
        style_axes(ax)
        if label is not None and legend:
            paper_legend(ax)
    return ax
