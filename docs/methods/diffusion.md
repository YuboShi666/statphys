# Diffusions and numerical integration

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Wiener diffusion** | Free isotropic motion in d dimensions | Ensemble mean squared displacement equals 2dDt. | [Uhlenbeck 1930](https://doi.org/10.1103/physrev.36.823) | Core | `brownian` `msd` `brownian_bridge` |
| **Overdamped Langevin dynamics** | Position dynamics after momentum relaxation | Resolve the drift timescale and check the Boltzmann density in a trap. | [Kramers 1940](https://doi.org/10.1016/s0031-8914%2840%2990098-2) | Core | `overdamped` |
| **Inertial Langevin dynamics** | Ballistic to diffusive crossover | At equilibrium the velocity variance is kBT/m per component. | [Uhlenbeck 1930](https://doi.org/10.1103/physrev.36.823) | Core | `underdamped` |
| **Ornstein–Uhlenbeck process (OU)** | Mean-reverting Gaussian fluctuations with exact grid transitions | The stationary variance is D/r for positive decay rate r. | [Gillespie 1996](https://doi.org/10.1103/physreve.54.2084) | Core | `ornstein_uhlenbeck` `ou_noise` `linear_sde` `linear_transition` |
| **Geometric Brownian motion** | Multiplicative growth with exactly known log moments | Numerical steps can cross zero even when the exact process stays positive. | [Higham 2001](https://doi.org/10.1137/s0036144500378302) | Core | `fast_langevin` `polynomial_sde` |
| **Jump diffusion** | Continuous fluctuations plus discontinuous shocks | Separate jump compensation from continuous drift. | [Merton 1976](https://doi.org/10.1016/0304-405x%2876%2990022-2) | Core | `jump_diffusion` |
| **State-dependent mobility** | Thermal diffusion with position-dependent friction | State the stochastic convention and include the required drift correction. | [Lau 2007](https://doi.org/10.1103/physreve.76.011123) | Theory | Literature |
| **Euler–Maruyama** | Fixed-step Itô simulation | Check strong convergence using coupled Brownian increments. | [Higham 2001](https://doi.org/10.1137/s0036144500378302) | Core | `solve_langevin` `solve_system` `solve_sde` `solve_vector` `polynomial_sde` `linear_sde` |
| **Stochastic Heun** | Stratonovich integration with matrix-valued noise | Reuse the same noise in the predictor and corrector. | [Mannella 2025](https://doi.org/10.3390/e27090910) | Core | `solve_langevin` `solve_system` `solve_sde` `solve_vector` `polynomial_sde` `linear_sde` |
| **Milstein scheme** | Higher strong accuracy for smooth scalar diffusions | Noncommuting noise requires additional iterated integrals. | [Milstein 1995](https://doi.org/10.1007/978-94-015-8455-5) | Core | `solve_sde` `polynomial_sde` |
| **Stochastic Runge–Kutta methods** | Higher-order path integration | Match order conditions to the actual noise structure. | [Rößler 2010](https://doi.org/10.1137/09076636x) | Core | `solve_system` |
| **BAOAB splitting** | Sampling separable inertial Langevin systems | Check both configurational and velocity statistics at finite step. | [Leimkuhler 2012](https://doi.org/10.1093/amrx/abs010) | Core | `underdamped` |
| **Retrospective exact diffusion sampling** | Remove grid bias in eligible diffusion families | Requires tractable path bounds and acceptance probabilities. | [Beskos 2006](https://doi.org/10.3150/bj/1165269151) | Core | Literature |
| **Multilevel Monte Carlo (MLMC)** | Estimate observables using coupled coarse and fine paths | Measure the decay of level-difference variance before allocating samples. | [Giles 2008](https://doi.org/10.1287/opre.1070.0496) | External | Literature |
| **Fokker–Planck equation** | Propagate low-dimensional probability densities | Check conservation, positivity and the boundary flux. | [Risken 1996](https://doi.org/10.1007/978-3-642-61544-3_6) | External | Literature |
| **Kramers–Moyal estimation** | Infer drift and diffusion from conditional increments | Estimate finite-lag bias and check whether a diffusion truncation is credible. | [Friedrich 2011](https://doi.org/10.1016/j.physrep.2011.05.003) | Core | Literature |
| **Hydrodynamically coupled Brownian dynamics** | Correlated displacements of suspended particles | A configuration-dependent mobility can require thermal drift. | [Ermak 1978](https://doi.org/10.1063/1.436761) | External | Literature |
| **Dissipative particle dynamics (DPD)** | Mesoscopic fluid particles with pairwise thermostats | Check momentum conservation and matched dissipation and noise. | [Groot 1997](https://doi.org/10.1063/1.474784) | Core | Literature |
| **Direct simulation Monte Carlo (DSMC)** | Dilute gas transport by stochastic collisions | Resolve the mean free path and mean collision time. | [Bird 1994](https://doi.org/10.1093/oso/9780198561958.001.0001) | External | Literature |
