# Nonequilibrium statistics and response

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Network currents and cycle affinities** | Locate steady circulating probability in a graph | At stationarity the current divergence vanishes even with nonzero cycles. The API returns edge currents. | [Schnakenberg 1976](https://doi.org/10.1103/revmodphys.48.571) | Core | `currents` |
| **Ensemble entropy production rate** | Measure irreversibility from opposite probability fluxes | Missing reverse transitions can give an infinite rate. Coarse graining can hide dissipation. | [Seifert 2012](https://doi.org/10.1088/0034-4885/75/12/126001) | Core | `entropy_production` |
| **Trajectory entropy production** | Compare probabilities of forward and reversed histories | Specify the reverse protocol, initial laws and time-reversal parity of velocities. | [Seifert 2012](https://doi.org/10.1088/0034-4885/75/12/126001) | Core | `trajectory_entropy` `entropy_budget` |
| **Jarzynski equality** | Estimate a free-energy difference from nonequilibrium work | Start from equilibrium and check convergence of the low-work tail. | [Jarzynski 1997](https://doi.org/10.1103/physrevlett.78.2690) | Core | `jarzynski` |
| **Crooks work relation** | Compare work distributions of forward and reverse protocols | Use matched equilibrium endpoints and check overlap near the crossing. | [Crooks 1999](https://doi.org/10.1103/physreve.60.2721) | Core | `crooks_log_ratio` |
| **Hummer–Szabo reconstruction** | Recover a profile from repeated driven pulling trajectories | Track the applied bias and work sign convention consistently. | [Hummer 2001](https://doi.org/10.1073/pnas.071034098) | External | Literature |
| **Hatano–Sasa relation** | Quantify excess driving between steady states | Start a piecewise constant protocol in its initial stationary law when testing the identity. | [Hatano 2001](https://doi.org/10.1103/physrevlett.86.3463) | Core | `hatano_sasa` |
| **Thermodynamic uncertainty relation** | Bound dissipation using precision of an integrated current | Use steady long-time antisymmetric currents on bidirectional finite networks. | [Barato 2015](https://doi.org/10.1103/physrevlett.114.158101) | Theory | `thermodynamic_uncertainty` |
| **Harada–Sasa equality** | Relate dissipation to response and correlation spectra | Match the Langevin dynamics and accessible degrees of freedom to the identity. | [Harada 2005](https://doi.org/10.1103/physrevlett.95.130602) | Theory | Literature |
| **Classical linear response** | Predict weak-field response from equilibrium correlations | Check proportionality when reducing perturbation amplitude. | [Kubo 1957](https://doi.org/10.1143/jpsj.12.570) | Core | `step_response` |
| **Green–Kubo transport estimate** | Integrate equilibrium current correlations | Test the cutoff and uncertainty of long-time tails. | [Jones 2012](https://doi.org/10.1063/1.3700344) | Core | `green_kubo` |
| **Stochastic pumping** | Accumulate net transport under cyclic rate modulation | Separate the adiabatic geometric contribution from a steady bias. | [Sinitsyn 2007](https://doi.org/10.1209/0295-5075/77/58001) | Core | Literature |
| **Large-deviation rate function** | Characterize tails of time-integrated observables | Use an irreducible finite network with a current inside the range of the bias bracket. | [Touchette 2009](https://doi.org/10.1016/j.physrep.2009.05.002) | Core | `jump_rate_function` |
| **Cloning or population dynamics** | Estimate scaled cumulant generating functions by path selection | Extrapolate both population and observation time to assess bias. | [Giardinà 2006](https://doi.org/10.1103/physrevlett.96.120603) | Core | Literature |
| **Generalized Doob transform** | Construct dynamics typical of a conditioned ensemble | Check the dominant eigenfunction and normalization of the driven generator. | [Chetrite 2014](https://doi.org/10.1007/s00023-014-0375-8) | Core | `tilted_generator` `doob_transform` |
