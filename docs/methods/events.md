# Event clocks and discrete jumps

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Poisson process** | Independent arrivals at a constant rate | Counts have equal mean and variance under the model. Check independent increments too. | [Cox 1983](https://doi.org/10.1007/978-3-642-82014-4_6) | External | `poisson_process` `poisson_arrivals` |
| **Lewis–Shedler thinning** | Time-varying arrivals with a known rate envelope | Verify domination everywhere. A loose bound wastes proposals. | [Lewis 1979](https://doi.org/10.1002/nav.3800260304) | Core | `poisson_arrivals` |
| **Cox process** | Arrival counts driven by a latent random intensity | Condition on the intensity path. Overdispersion alone cannot identify its law. | [Cox 1955](https://doi.org/10.1111/j.2517-6161.1955.tb00188.x) | Core | `poisson_process` |
| **Hawkes process** | Self-exciting or mutually exciting event streams | A common exponential decay is assumed. Stationarity requires a subcritical branching matrix. | [Hawkes 1971](https://doi.org/10.1093/biomet/58.1.83) | Core | `hawkes` `hawkes_mean` |
| **Renewal process** | Independent, identically distributed interarrival times | A randomly observed residual waiting time is generally length biased. | [Cox 1983](https://doi.org/10.1007/978-3-642-82014-4_6) | Core | `renewal_times` |
| **Semi-Markov process** | Transition-dependent waiting times and aging | Use a fresh holding time at the start. Occupation depends on dwell times. | [Pyke 1961](https://doi.org/10.1214/aoms/1177704863) | Core | `semi_markov` |
| **Piecewise-deterministic Markov process (PDMP)** | Deterministic flow punctuated by random jumps | Integrate the hazard along the evolving state. | [Davis 1984](https://doi.org/10.1111/j.2517-6161.1984.tb01308.x) | Theory | Literature |
| **Gillespie direct method (SSA)** | Exact continuous-time paths with competing exponential clocks | Event cost rises with total rate. Verify the exponential holding law. | [Gillespie 1977](https://doi.org/10.1021/j100540a008) | Core | `gillespie` `jump_process` `AffineRates` `gillespie_ensemble` |
| **Gibson–Bruck next reaction** | Many channels with sparse dependencies | Update all affected clocks. Benchmark queue overhead for small networks. | [Gibson 2000](https://doi.org/10.1021/jp993732q) | Core | Literature |
| **Modified next reaction** | Explicit time dependence or scheduled delays | Separate initiation from completion and preserve integrated hazards. | [Anderson 2007](https://doi.org/10.1063/1.2799998) | Core | Literature |
| **Temporal Gillespie algorithm** | Events on time-varying graphs | Supply a piecewise constant schedule of finite rate matrices. | [Vestergaard 2015](https://doi.org/10.1371/journal.pcbi.1004579) | Core | `protocol_gillespie` |
| **Tau-leaping** | Many firings during an interval of slowly varying propensities | Use fixed steps. Refine the grid and check count boundaries. | [Gillespie 2001](https://doi.org/10.1063/1.1378322) | Core | `tau_leap` |
| **Uniformization** | Evaluate a bounded-rate jump chain by a Poisson mixture | Bound the omitted Poisson tail. Fast outlier rates increase work. | [Gross 1984](https://doi.org/10.1287/opre.32.2.343) | External | Literature |
| **Continuous-time master equation (CTMC)** | Evolve probabilities under a fixed finite generator | Rows of Q sum to zero. Compare probability mass at all output times. | [Schnakenberg 1976](https://doi.org/10.1103/revmodphys.48.571) | External | `rate_matrix` `master_equation` |
| **Invariant law of a finite chain** | Long-time state populations | Test πQ=0 and uniqueness of the closed class. | [Hunter 2016](https://doi.org/10.1515/spma-2016-0015) | Core | `stationary` |
| **Finite state projection (FSP)** | Time-dependent probabilities in a truncated count space | Track leaked probability before normalizing any result. | [Munsky 2006](https://doi.org/10.1063/1.2145882) | Core | Literature |
| **Quasi-stationary distribution** | Long-lived populations conditioned on survival | Keep absorbing mass separate from the conditional survivor law. | [Kijima 1991](https://doi.org/10.1017/s0021900200042364) | Core | Literature |
