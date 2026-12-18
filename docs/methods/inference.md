# Filtering, trajectory analysis and numerical accuracy

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Kalman filter** | Track a linear Gaussian state from noisy observations | Inspect innovation whiteness and the covariance model. | [Kalman 1960](https://doi.org/10.1115/1.3662552) | External | Literature |
| **Hidden Markov model (HMM)** | Infer hidden regimes from an observation sequence | Use scaled forward–backward messages and check geometric dwell times. | [Rabiner 1989](https://doi.org/10.1109/5.18626) | External | Literature |
| **Viterbi path decoding** | Find the most probable complete sequence of states | Marginal state probabilities answer a different question. | [Rabiner 1989](https://doi.org/10.1109/5.18626) | External | Literature |
| **Bootstrap particle filter** | Approximate a nonlinear, non-Gaussian filtering law | Track effective sample size and ancestral collapse. | [Gordon 1993](https://doi.org/10.1049/ip-f-2.1993.0015) | External | Literature |
| **Sequential Monte Carlo samplers** | Move weighted particles through intermediate target distributions | Check incremental weight variance and rejuvenation quality. | [Del Moral 2006](https://doi.org/10.1111/j.1467-9868.2006.00553.x) | External | Literature |
| **Approximate Bayesian computation (ABC)** | Infer parameters using model simulations and summary statistics | Assess sensitivity to the tolerance and summary choice. | [Beaumont 2002](https://doi.org/10.1093/genetics/162.4.2025) | External | Literature |
| **Sequential ABC** | Concentrate simulation effort by reducing tolerance in stages | Correct particle weights for the evolving proposal. | [Bonassi 2015](https://doi.org/10.1214/14-ba891) | External | Literature |
| **Welch power spectrum** | Estimate power by averaging windowed periodograms | Report window, overlap, resolution and PSD convention. | [Welch 1967](https://doi.org/10.1109/tau.1967.1161901) | External | `noise_spectrum` |
| **Autocorrelation and Wiener–Khinchin analysis** | Relate temporal dependence to spectral power | The API computes pair-normalized linear autocorrelation. A finite estimate need not have a nonnegative spectrum. | [Wiener 1930](https://doi.org/10.1007/bf02546511) | Core | `autocorrelation` `cross_correlation` `TimeSeries` |
| **Periodic spatial correlation** | Measure ordering as a function of displacement | Subtracting each sample mean suppresses the zero mode. Choose the connected convention explicitly. | [Hohenberg 1977](https://doi.org/10.1103/revmodphys.49.435) | Core | `spatial_correlation` |
| **Detrended fluctuation analysis (DFA)** | Compare fluctuation amplitude over observation scales | Check crossover sensitivity to trend order and fitting range. | [Peng 1994](https://doi.org/10.1103/physreve.49.1685) | Core | Literature |
| **Transfer entropy** | Measure predictive information in lagged variables | Use surrogates and consider common drivers before interpreting directionality. | [Schreiber 2000](https://doi.org/10.1103/physrevlett.85.461) | Theory | Literature |
| **Block bootstrap** | Resample intervals while retaining local dependence | Check several block lengths relative to the correlation time. | [Kunsch 1989](https://doi.org/10.1214/aos/1176347265) | External | Literature |
| **Blocking and standard errors** | Estimate uncertainty of a correlated sample mean | Look for a plateau as block length increases, with enough blocks remaining. | [Flyvbjerg 1989](https://doi.org/10.1063/1.457480) | Core | `block_sem` |
| **Between-chain convergence diagnostic** | Compare independent chains from dispersed initial states | Agreement among chains cannot exclude a shared missed mode. | [Gelman 1992](https://doi.org/10.1214/ss/1177011136) | External | Literature |
| **Randomized quasi-Monte Carlo** | Reduce integration variance using scrambled low-discrepancy nets | Estimate uncertainty across independent scrambles. | [Owen 1997](https://doi.org/10.1137/s0036142994277468) | External | Literature |
