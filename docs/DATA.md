# Research data and attribution

The [applications](applications/README.md) report new StatPhys runs. Each script
records or fixes its seeds. Statistical uncertainty describes the simulation.
It does not cover parameter fits, plot-reading precision or equilibration.

| Files under `docs/_data/` | Source and interpretation |
| --- | --- |
| `replicas.csv`, `comparison.csv` | 16 simulation batches per parameter. The reference column evaluates the formulas below. |
| `howse.png`, `wolff.png`, `barato.png`, `baoab.png`, `ring.png` | Original plots of these batches and independently computed predictions. |
| `glauber.csv`, `glauber_replicas.csv` | StatPhys simulations on a 20 × 20 lattice. The long window reruns the same eight cold control seeds. |
| `glauber_fig3.csv` | Approximate numerical readings of the two observables in Shi et al., Fig. 3, at 16 selected temperatures on a 100 × 100 lattice. |
| `glauber.png`, `glauber_warmup.png` | Original graphics. Markers and bars use StatPhys runs. Dashed lines use the attributed readings below. |

## Analytic predictions

- [Howse et al. (2007)](https://doi.org/10.1103/PhysRevLett.99.048102), Eq. (1), evaluated with their reported fit parameters. A single rounded reading in the text gives context for Fig. 3.
- [Wolff (2008)](https://arxiv.org/abs/0808.3934v2), Table 1, E(21), defines the observable. The text compares one row. The plotted reference uses the periodic Ising partition function of [Ferdinand and Fisher (1969)](https://doi.org/10.1103/PhysRev.185.832).
- [Barato and Seifert (2015)](https://doi.org/10.1103/PhysRevLett.114.158101), Eq. (22), evaluated for equal forward rates of 2 and equal backward rates of 1.
- [Leimkuhler and Matthews (2013)](https://arxiv.org/abs/1304.3269), Table I, evaluated for a unit harmonic oscillator. The pinned ring uses a separate normal-mode calculation.

## XY comparison

Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
[Hamiltonian description of non-reciprocal interactions](https://doi.org/10.1038/s41567-026-03317-0),
*Nature Physics* **22**, 1350–1359 (2026), [Fig. 3, p. 1354](https://www.nature.com/articles/s41567-026-03317-0/figures/3).
© The Author(s) 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The comparison selects
16 temperatures, rounds magnetization to four decimals and specific heat to
three, redraws the curves as dashed lines and overlays new simulations.

The CSV preserves the readings taken from [arXiv v5, p. 5](https://arxiv.org/abs/2505.05246v5).
We checked both panels against the published vector paths. In each panel,
use the 0.3 and 0.9 ticks for temperature, then 0 and 0.9 for magnetization
or 0 and 15 for specific heat. Match each selected temperature to a vertex
of the corresponding curve without interpolating. All 96 abscissae agree
within 0.000006 in T/J. The largest absolute differences from the journal
are below 0.0000485 in magnetization and 0.000586 in specific heat. These
bounds describe reading and rounding, not the error of a physical model.
See the [simulation limits](applications/glauber.rst).

To repeat this check with the [publisher PDF](https://www.nature.com/articles/s41567-026-03317-0.pdf),
install PyMuPDF in a separate environment and run
`python tools/check_figure3.py /path/to/article.pdf`. The checker expects
the journal layout and reads only the selected points.

The authors' [research data archive](https://doi.org/10.5281/zenodo.19427734)
describes v4 and lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for its data directory.
The readings come from the plotted curves. No article PDF, original artwork
or external data archive is bundled. Credit the paper and indicate changes
when adapting its figure. The StatPhys MIT license covers original work.
