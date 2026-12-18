# Fluctuating fields and critical dynamics

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Model A dynamics** | Relax a nonconserved scalar order parameter | Noise and local dissipation must be paired for equilibrium sampling. | [Hohenberg 1977](https://doi.org/10.1103/revmodphys.49.435) | Core | Literature |
| **Model B and Cahn–Hilliard–Cook dynamics** | Coarsen a conserved scalar field under thermal noise | Apply noise as a flux. Verify conservation of the zero mode. | [Cook 1970](https://doi.org/10.1016/0001-6160%2870%2990144-6) | Core | Literature |
| **Model C dynamics** | Couple a relaxing order parameter to a conserved scalar density | Check which field is conserved before assigning a dynamic exponent. | [Hohenberg 1977](https://doi.org/10.1103/revmodphys.49.435) | Core | Literature |
| **Model H dynamics** | Critical fluid mixtures with advection | A conserved composition and momentum field require consistent boundary conditions. | [Hohenberg 1977](https://doi.org/10.1103/revmodphys.49.435) | External | Literature |
| **Edwards–Wilkinson equation** | Linear stochastic interface growth | Remove the translating zero mode when estimating interface width. | [Edwards 1982](https://doi.org/10.1098/rspa.1982.0056) | Core | Literature |
| **Kardar–Parisi–Zhang equation (KPZ)** | Nonlinear kinetic roughening | Test spatial and temporal convergence of the slope discretization. | [Kardar 1986](https://doi.org/10.1103/physrevlett.56.889) | Core | Literature |
| **Fluctuating hydrodynamics** | Noisy conserved fluxes in finite-volume cells | Check the static structure factor against discrete fluctuation–dissipation. | [Donev 2010](https://doi.org/10.2140/camcos.2010.5.149) | External | Literature |
| **Dean density equation** | Rewrite interacting Brownian particles as a fluctuating density | The microscopic density is singular. Specify coarse graining before discretizing. | [Dean 1996](https://doi.org/10.1088/0305-4470/29/24/001) | Core | Literature |
| **Martin–Siggia–Rose response functional** | Represent dynamical correlations with auxiliary response fields | Fix the time discretization and preserve causality. | [Martin 1973](https://doi.org/10.1103/physreva.8.423) | Theory | Literature |
| **Janssen–De Dominicis dynamic functional** | Compute critical response and dynamic scaling | Handle multiplicative-noise Jacobians consistently. | [Janssen 1976](https://doi.org/10.1007/bf01316547) | Theory | Literature |
| **Doi–Peliti representation** | Analyze classical reaction and diffusion histories with generating fields | Creation and annihilation symbols encode classical counts. Observable moments require proper ordering. | [Täuber 2005](https://doi.org/10.1088/0305-4470/38/17/r01) | Theory | Literature |
| **Macroscopic fluctuation theory** | Study atypical density and current histories | Specify mobility, diffusivity, boundary reservoirs and the hydrodynamic scaling. | [Bertini 2015](https://doi.org/10.1103/revmodphys.87.593) | Theory | Literature |
| **Binder cumulant and finite-size crossings** | Compare ordering across system sizes | Report all isolated crossings and repeat at finer temperature spacing. | [Binder 1981](https://doi.org/10.1007/bf01293604) | Core | `binder_cumulant` `crossings` `ising_scan` |
| **Helicity modulus scaling** | Diagnose a two-dimensional vortex-unbinding transition | Account for logarithmic finite-size corrections near a BKT transition. | [Weber 1988](https://doi.org/10.1103/physrevb.37.5986) | Core | Literature |
