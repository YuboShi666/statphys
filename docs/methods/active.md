# Active particles, biological motion and collective order

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Active Brownian particle (ABP)** | Self-propelled motion with rotational diffusion | Check orientation correlations separately from long-time translational diffusion. | [Bechinger 2016](https://doi.org/10.1103/revmodphys.88.045006) | Core | `active_particles` |
| **Run-and-tumble process (RTP)** | Persistent runs interrupted by discrete reorientations | The post-tumble angle distribution affects persistence. | [Tailleur 2008](https://doi.org/10.1103/physrevlett.100.218103) | Core | `active_particles` |
| **Active Ornstein–Uhlenbeck particle (AOUP)** | Persistent Gaussian self-propulsion | A correlated propulsive force need not satisfy equilibrium fluctuation–dissipation. | [Fodor 2016](https://doi.org/10.1103/physrevlett.117.038103) | Core | `active_particles` |
| **Velocity-jump transport** | Coarse-grain biased reorientation into a transport law | A drift-diffusion limit requires scale separation from the turning time. | [Schnitzer 1993](https://doi.org/10.1103/physreve.48.2553) | Core | Literature |
| **Vicsek alignment** | Polar order in moving noisy agents | Specify update order, boundaries and whether noise acts on angles or vectors. | [Vicsek 1995](https://doi.org/10.1103/physrevlett.75.1226) | Core | `vicsek` |
| **Toner–Tu theory** | Large-scale order and fluctuations in moving polar flocks | Check conserved fields and anisotropy relative to the mean motion. | [Toner 1995](https://doi.org/10.1103/physrevlett.75.4326) | Theory | Literature |
| **Motility-induced phase separation (MIPS)** | Clustering due to density-dependent slowing | Separate transient aggregation from phase coexistence by size and time scans. | [Cates 2015](https://doi.org/10.1146/annurev-conmatphys-031214-014710) | Core | Literature |
| **Noisy Kuramoto oscillators** | Synchronization of phases with frequency disorder | Compare finite-size fluctuations with the order parameter and specify the noise law. | [Acebrón 2005](https://doi.org/10.1103/revmodphys.77.137) | Core | `kuramoto` |
| **Nonreciprocal vision-cone XY dynamics** | Test angular order with direction-dependent interactions | Update rules influence steady currents. A reciprocal XY energy need not exist. | [Loos 2023](https://doi.org/10.1103/physrevlett.130.198301) | Core | `NonreciprocalXY` `Langevin` `cone_monte_carlo` |
| **Nonreciprocal kinetic Ising model** | Driven spin populations with asymmetric couplings | Distinguish quenched fields from dynamical noise and test detailed balance. | [Avni 2025](https://doi.org/10.1103/physrevlett.134.117103) | Core | `kinetic_ising` |
| **Voter process** | Neighbor copying, coarsening and consensus times | Copy direction and degree heterogeneity can change the conserved average. | [Redner 2019](https://doi.org/10.1016/j.crhy.2019.05.004) | Core | Literature |
| **Asymmetric simple exclusion process (ASEP)** | Driven single-file transport with hard exclusion | Distinguish open boundaries from a periodic ring when comparing currents. | [Schadschneider 2011](https://doi.org/10.1016/b978-0-444-52853-7.00004-x) | Core | Literature |
| **Contact process** | An absorbing-state transition on a noisy lattice | Finite systems can go extinct. Distinguish survival-conditioned from unconditional averages. | [Harris 1974](https://doi.org/10.1214/aop/1176996493) | Core | Literature |
| **Random sequential adsorption** | Irreversible deposition and jamming | Track rejection probability as coverage approaches saturation. | [Evans 1993](https://doi.org/10.1103/revmodphys.65.1281) | Core | Literature |
| **Newman–Ziff percolation** | Compute connectivity across occupation probabilities | Convert fixed-occupation statistics to the desired binomial ensemble. | [Newman 2001](https://doi.org/10.1103/physreve.64.016706) | External | Literature |
