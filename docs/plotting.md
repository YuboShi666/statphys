# Paper figures

[Vector PDF](ising.pdf) · [Complete example](../examples/phase.py)

The default scan style follows [Shi et al., Fig. 3](https://www.nature.com/articles/s41567-026-03317-0/figures/3) for axes, temperature labels and color, and [Shi et al., Fig. 2](https://arxiv.org/pdf/2608.20139v3#page=4) for hollow markers and a shared key. [Hu et al., Fig. 1d](https://arxiv.org/pdf/2603.22396v2#page=2) illustrates the line-only alternative. The reproduction uses Matplotlib's bundled Computer Modern fonts and requires no external TeX installation.

![Paper-style four-panel Ising figure](ising.png)

## Default scan

```python
import statphys as sp

data = sp.ising_scan(8, [1.9, 2.1, 2.3, 2.5], seed=7, algorithm="wolff")
ax = sp.plot_scan(data, "energy", error="energy_sem", label="$L=8$")
with sp.paper_style():
    ax.figure.savefig("energy.pdf", bbox_inches="tight")
```

Red circles, green squares and blue triangles distinguish the first three series even in grayscale. The corresponding colors are #C82423, #6BBE92 and #2878B5. Error bars can be smaller than the markers. To draw lines alone pass `marker=""`. Use `color`, `linestyle`, `xlabel` and `ylabel` for overrides. Specify units in labels when changing conventions.

## Existing figures

Use `with sp.paper_style():` around construction and saving to apply scoped Matplotlib defaults. `sp.style_axes(ax)` styles an existing axes. `sp.panel_label(ax, "a")` places an external panel label. For a shared legend, pass `legend=False` to each scan call and then use `sp.paper_legend(ax, shared=True, ncol=3)`. Reserve bottom space with `fig.subplots_adjust(bottom=.2)`. The helper deduplicates series by their displayed labels.

The example exports a 7.2-inch-wide vector PDF with embedded TrueType fonts and a 300 dpi PNG. The vertical reference line is the exact infinite-lattice result. It is independent of the Monte Carlo estimates. Curves connect the actual sampled points without smoothing.
