# Applications in biophysics and statistical physics

[Simulation code](../../examples/paper_applications.py) · [Original 21 comparisons](../_data/comparison.csv) · [336 batch estimates with seeds](../_data/replicas.csv) · [Guide](../README.md)

## Constrained Monte Carlo for nonreciprocal XY spins

[Shi et al., Eq. (6) and Fig. 3](https://doi.org/10.1038/s41567-026-03317-0) ·
[Walkthrough](glauber.rst) · [Python and C++ sampler](../../examples/constrained_glauber.py) ·
[Basic implementation](../../examples/basic.py) · [Results](../_data/glauber.csv) ·
[Seeds and trajectory moments](../_data/glauber_replicas.csv) · [Digitized curves](../_data/glauber_fig3.csv)

![Magnetization and energy fluctuations](../_data/glauber.png)

At T/J ≈ 0.7898 the constrained and Langevin runs differ in mean magnetization by 0.0224.
The selfish and Langevin runs differ by 0.1306. Markers show new L = 20 simulations.
Dashed curves connect readings from Fig. 3 at L = 100. Bars show magnetization
standard deviations. Finite size and limited relaxation may both affect the comparison.

![Paired warm-up check at T/J = 0.2864](../_data/glauber_warmup.png)

The coldest selfish point uses the longer of these two windows. Replaying the
same eight seeds with ten times the warm-up reduced the pooled energy fluctuation
statistic from 41.74 to 0.849 at fixed size. Both windows are in the CSV files.

```sh
python examples/constrained_glauber.py --study --workers 3 --reference docs/_data/glauber_fig3.csv
```

## Other paper comparisons

Run these commands in a virtual environment from the repository root.

```sh
python -m pip install -e ".[plot]"
python examples/paper_applications.py --out comparisons
```

Each estimate below is the mean and one standard error across 16 independent simulation batches. Rows from the same colloid trajectories are correlated across lag times. These errors describe sampling only. They do not account for time-step bias, finite warm-up, uncertainty in experimental parameters or precision of graph readings.

| Study and observable | StatPhys | Reference | What was compared |
| --- | ---: | ---: | --- |
| [Howse et al.](https://arxiv.org/abs/0706.4406), mean squared displacement at 10 s | 312.26 ± 1.14 µm² | 314.54 µm² | Eq. (1) evaluated at the fit parameters from Fig. 3. |
| [Wolff](https://arxiv.org/abs/0808.3934v2), critical Ising bond product, L = 32 | 0.71601 ± 0.00049 | 0.71683 | [Exact finite-size prediction](wolff.rst). Wolff reports 0.7171 ± 0.0003 in Table 1, E(21). |
| [Barato and Seifert](https://arxiv.org/abs/1502.05944v2), motor Fano factor, N = 4 | 0.75034 ± 0.00468 | 0.75 | Eq. (22) for uniform rates 2 and 1 at equality. |
| [Leimkuhler and Matthews](https://arxiv.org/abs/1304.3269), harmonic position second moment, step 0.5 | 1.00085 ± 0.00162 | 1 | BAOAB prediction in Table I with the unit parameters of Fig. 3. |
| StatPhys extension, 4,096 coupled oscillators, step 0.25 | 0.44729 ± 0.00035 | 0.44721 | Long-ring normal-mode prediction derived here. |

## Where the curves disagree

![Propulsion and diffusion](../_data/howse.png)

At 10 s the simulated ensemble falls about 0.7% below the fitted law. A single experimental trace in Fig. 3 reaches approximately 336 µm². The paper reports a single measured trajectory. The simulation averages many independent paths using the reported fit parameters. This distinction matters when interpreting a visible residual.

## Compare like observables

![Critical spin correlations](../_data/wolff.png)

StatPhys samples spin clusters. Wolff sampled the graphical expansion. The common observable is the equilibrium bond product, obtained from the total spin energy by dividing by −2L². The curve evaluates the [finite-lattice partition function](https://doi.org/10.1103/PhysRev.185.832). Each estimate lies within two simulation standard errors of the exact value.

![Molecular motor counting](../_data/barato.png)

For a uniform motor, count signed turns in units of 1/N per jump. The comparison tests a theoretical equality using simulated current fluctuations.

![Thermal oscillator](../_data/baoab.png)

![Coupled ring](../_data/ring.png)

The last two plots test configurational sampling. Accurate second moments alone do not guarantee accurate transport coefficients or time correlations. The built guide includes the model equations, parameters, embedded Python functions and complete tables.
