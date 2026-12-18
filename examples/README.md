# Example code and sources

The scripts and teaching parameters are original StatPhys examples. The links identify
methods and physical models. The [paper comparisons](../docs/applications/README.md)
separately identify measured data, theoretical predictions and new simulations.

## Start with a solver or build a loop

Each [recipe](../docs/_data/recipes.json) or [gallery function](gallery.py) has a
corresponding implementation in [basic.py](basic.py). Use the function names
below to locate the individual steps. The [quickstart](../docs/en/quickstart.rst)
uses the pinned ring. See [xy_study.py](xy_study.py) for an eight-condition scan.

| Lesson | Functions in basic.py | Method sources |
| --- | --- | --- |
| quickstart | `direct_path` | [Gillespie (1977), direct simulation of reaction events](https://doi.org/10.1021/j100540a008) |
| brownian | `free_paths` | [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) |
| langevin | `baoab` | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |
| noise | `ou` | [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) |
| sde | `geometric` | [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) |
| memory | `embedded_bath` | [Baczewski and Bond (2013), positive Prony series](https://doi.org/10.1063/1.4815917) · [Van Loan (1978), integrals of matrix exponentials](https://doi.org/10.1109/TAC.1978.1101743) |
| jump | `direct_path` | [Gillespie (1977), direct simulation of reaction events](https://doi.org/10.1021/j100540a008) · [Schnakenberg (1976), currents and cycle affinities](https://doi.org/10.1103/RevModPhys.48.571) |
| monte | `gaussian_chain` | [Hastings (1970), acceptance rule](https://doi.org/10.1093/biomet/57.1.97) · [Geyer (1992), initial sequence estimators](https://doi.org/10.1214/ss/1177011137) |
| xy | `xy_steps` | [Loos et al. (2023), vision-cone XY model](https://doi.org/10.1103/PhysRevLett.130.198301) · [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) · [Lebowitz and Spohn (1999), irreversibility of path probabilities](https://doi.org/10.1023/A:1004589714161) |
| thermo | `ring_rates` | [Schnakenberg (1976), currents and cycle affinities](https://doi.org/10.1103/RevModPhys.48.571) |
| rare | `tilted_counts` | [Chetrite and Touchette (2015), conditioned Markov processes](https://doi.org/10.1007/s00023-014-0375-8) · [Skellam (1946), difference of Poisson counts](https://doi.org/10.2307/2981372) |
| analysis | `ou`, `analyze` | [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) · [Welch (1967), averaged periodograms](https://doi.org/10.1109/TAU.1967.1161901) · [Geyer (1992), initial sequence estimators](https://doi.org/10.1214/ss/1177011137) |
| scans | `diffusion_scan` | [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) · [NumPy, parallel random streams](https://numpy.org/doc/stable/reference/random/parallel.html) |
| plotting | `energy_points` | [Wolff (1989), single-cluster updates](https://doi.org/10.1103/PhysRevLett.62.361) · [Flyvbjerg and Petersen (1989), blocking correlated data](https://doi.org/10.1063/1.457480) |
| plot-brownian | `free_paths` | [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) |
| plot-fluctuations | `ou` | [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) |
| plot-ising | `wolff` | [Wolff (1989), single-cluster updates](https://doi.org/10.1103/PhysRevLett.62.361) · [Onsager (1944), square Ising model](https://doi.org/10.1103/PhysRev.65.117) |
| plot-xy | `xy_steps` | [Loos et al. (2023), vision-cone XY model](https://doi.org/10.1103/PhysRevLett.130.198301) · [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) · [Lebowitz and Spohn (1999), irreversibility of path probabilities](https://doi.org/10.1023/A:1004589714161) |
| plot-waves | `baoab`, `wave_frames` | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |
| ring | `baoab`, `pinned_ring` | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |

## Scripts

| Script | Purpose | Sources |
| --- | --- | --- |
| [basic.py](basic.py) | Explicit implementations for the lessons below | [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) · [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) · [Gillespie (1977), direct simulation of reaction events](https://doi.org/10.1021/j100540a008) · [Shi, Moessner, Alert and Bukov (2026), constrained Glauber Monte Carlo, Eq. (6) and Fig. 3](https://doi.org/10.1038/s41567-026-03317-0) |
| [benchmark.py](benchmark.py) | Local timing experiment on a harmonic oscillator | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |
| [classical_noise.py](classical_noise.py) | Compare telegraph and Gaussian phase factors and count jumps | [Machlup (1954), random telegraph fluctuations](https://doi.org/10.1063/1.1721637) · [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) · [Schnakenberg (1976), currents and cycle affinities](https://doi.org/10.1103/RevModPhys.48.571) |
| [compare.py](compare.py) | Enumerate a two-by-two magnet and check its sampled energy | [Onsager (1944), square Ising model](https://doi.org/10.1103/PhysRev.65.117) · [Flyvbjerg and Petersen (1989), blocking correlated data](https://doi.org/10.1063/1.457480) |
| [compiled_force.py](compiled_force.py) | Compare NumPy and JIT execution on a double-well chain | [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) |
| [constrained_glauber.py](constrained_glauber.py) | Mirror-constrained Glauber, Langevin and selfish XY dynamics | [Shi, Moessner, Alert and Bukov (2026), constrained Glauber Monte Carlo, Eq. (6) and Fig. 3](https://doi.org/10.1038/s41567-026-03317-0) · [NumPy, parallel random streams](https://numpy.org/doc/stable/reference/random/parallel.html) |
| [coupled_chain.py](coupled_chain.py) | Thermal second moments derived from ring normal modes | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |
| [coupled_memory.py](coupled_memory.py) | Coupled linear noise, fractional relaxation and bath discretization | [Van Loan (1978), integrals of matrix exponentials](https://doi.org/10.1109/TAC.1978.1101743) · [Baczewski and Bond (2013), positive Prony series](https://doi.org/10.1063/1.4815917) |
| [custom_steps.py](custom_steps.py) | Directional phase coupling with a wrapped Euler step | [Kuramoto (1975), coupled phases](https://doi.org/10.1007/BFb0013365) · [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) |
| [event_currents.py](event_currents.py) | Event counts, tau-leap error and tilted currents | [Hawkes (1971), self-exciting events](https://doi.org/10.1093/biomet/58.1.83) · [Gillespie (2001), tau-leaping](https://doi.org/10.1063/1.1378322) · [Chetrite and Touchette (2015), conditioned Markov processes](https://doi.org/10.1007/s00023-014-0375-8) · [Skellam (1946), difference of Poisson counts](https://doi.org/10.2307/2981372) |
| [gallery.py](gallery.py) | Five demonstrations from the simulation gallery | [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) · [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) · [Wolff (1989), single-cluster updates](https://doi.org/10.1103/PhysRevLett.62.361) · [Loos et al. (2023), vision-cone XY model](https://doi.org/10.1103/PhysRevLett.130.198301) · [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) |
| [high_dimension.py](high_dimension.py) | Springs, memory, sparse and diagonal noise, MCMC and transport | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) · [Baczewski and Bond (2013), positive Prony series](https://doi.org/10.1063/1.4815917) · [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) · [Hastings (1970), acceptance rule](https://doi.org/10.1093/biomet/57.1.97) · [Gillespie (2001), tau-leaping](https://doi.org/10.1063/1.1378322) · [Gillespie (1977), direct simulation of reaction events](https://doi.org/10.1021/j100540a008) |
| [paper_applications.py](paper_applications.py) | Independent simulations and analytic predictions for four papers | [Howse et al. (2007), Fig. 3 and Eq. (1)](https://doi.org/10.1103/PhysRevLett.99.048102) · [Wolff (2008), Table 1, E(21)](https://arxiv.org/abs/0808.3934v2) · [Ferdinand and Fisher (1969), finite periodic lattice](https://doi.org/10.1103/PhysRev.185.832) · [Barato and Seifert (2015), Eq. (22)](https://doi.org/10.1103/PhysRevLett.114.158101) · [Leimkuhler and Matthews (2013), Table I and Fig. 3](https://arxiv.org/abs/1304.3269) |
| [paths.py](paths.py) | Ring, free diffusion, relaxation and a Gaussian bridge conditioned on its endpoint | [Leimkuhler and Matthews (online 2012), BAOAB splitting](https://doi.org/10.1093/amrx/abs010) · [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) · [Gillespie (1996), exact Ornstein–Uhlenbeck sampling](https://doi.org/10.1103/PhysRevE.54.2084) |
| [phase.py](phase.py) | Finite-size temperature scans and Binder crossings | [Wolff (1989), single-cluster updates](https://doi.org/10.1103/PhysRevLett.62.361) · [Onsager (1944), square Ising model](https://doi.org/10.1103/PhysRev.65.117) · [Flyvbjerg and Petersen (1989), blocking correlated data](https://doi.org/10.1063/1.457480) |
| [physics.py](physics.py) | Reduced-unit ensemble identities, free walks and rate equations | [Einstein (1905), diffusion law](https://doi.org/10.1002/andp.19053220806) · [Schnakenberg (1976), currents and cycle affinities](https://doi.org/10.1103/RevModPhys.48.571) |
| [process_gallery.py](process_gallery.py) | Covariance, spectra, persistent walks and strong convergence | [Wood and Chan (1994), Gaussian process simulation](https://doi.org/10.2307/1390903) · [Welch (1967), averaged periodograms](https://doi.org/10.1109/TAU.1967.1161901) · [Higham (2001), Euler and Milstein methods](https://doi.org/10.1137/S0036144500378302) |
| [vision_cone.py](vision_cone.py) | Reciprocal and directed snapshots with common noise | [Loos et al. (2023), vision-cone XY model](https://doi.org/10.1103/PhysRevLett.130.198301) |
| [xy_study.py](xy_study.py) | Independent replicas with matched physical observation windows | [Loos et al. (2023), vision-cone XY model](https://doi.org/10.1103/PhysRevLett.130.198301) · [Lebowitz and Spohn (1999), irreversibility of path probabilities](https://doi.org/10.1023/A:1004589714161) · [NumPy, parallel random streams](https://numpy.org/doc/stable/reference/random/parallel.html) |
