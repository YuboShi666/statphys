# Free energies and rare transitions

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Importance sampling** | Estimate a rare probability by changing the sampling law | Use the full likelihood ratio including the censored final dwell of a finite jump chain. | [L'Ecuyer 2009](https://doi.org/10.1002/9780470745403.ch2) | Core | `importance_probability` `current_tail` |
| **Girsanov reweighting** | Reweight diffusion paths after a drift change | Check absolute continuity and integrability. Changing diffusion can make path laws singular. | [Friedman 1975](https://doi.org/10.1016/b978-0-12-268201-8.50012-8) | Theory | Literature |
| **Cross-entropy adaptation** | Choose a proposal concentrated on a rare set | Use independent validation and watch for omitted modes. | [Ridder 2007](https://doi.org/10.1177/0037549707087713) | External | Literature |
| **Umbrella sampling** | Restrain a collective coordinate across successive windows | Check overlap and equilibration in orthogonal coordinates. | [Torrie 1977](https://doi.org/10.1016/0021-9991%2877%2990121-8) | Core | Literature |
| **Weighted histogram analysis method (WHAM)** | Combine biased histograms into a free-energy profile | Verify connected overlap and sensitivity to bin width. | [Kumar 1992](https://doi.org/10.1002/jcc.540130812) | External | Literature |
| **Bennett acceptance ratio (BAR)** | Estimate a two-state free-energy difference | Forward and reverse ensembles must overlap in reduced-energy differences. | [Bennett 1976](https://doi.org/10.1016/0021-9991%2876%2990078-4) | External | `bar` |
| **Multistate Bennett acceptance ratio (MBAR)** | Estimate normalization differences from several equilibrium states | Account for sample correlation and inspect the overlap matrix. | [Shirts 2008](https://doi.org/10.1063/1.2978177) | External | `mbar` |
| **Metadynamics** | Fill metastable basins with a history-dependent bias | Hidden slow coordinates can invalidate an apparently converged landscape. | [Laio 2002](https://doi.org/10.1073/pnas.202427399) | External | Literature |
| **Transition path sampling (TPS)** | Sample reactive paths by perturbing trajectories | Use the correct path weights and check for diverse reaction channels. | [Bolhuis 2000](https://doi.org/10.1088/0953-8984/12/8a/316) | External | Literature |
| **Transition interface sampling (TIS)** | Estimate rates from crossing probabilities along ordered interfaces | Check the interface ensembles and treatment of recrossings. | [Moroni 2004](https://doi.org/10.1016/j.physa.2004.04.033) | Core | Literature |
| **Transition path theory (TPT)** | Find committors and reactive currents on a Markov network | Use both backward and forward committors out of equilibrium. | [E 2006](https://doi.org/10.1007/s10955-005-9003-9) | Core | Literature |
| **Forward flux sampling (FFS)** | Estimate rare transition rates under driven dynamics | Measure the initial basin flux and retain representative crossing configurations. | [Allen 2009](https://doi.org/10.1088/0953-8984/21/46/463102) | Core | Literature |
| **Weighted ensemble** | Resample weighted replicas to maintain rare trajectories | Conserve total weight and account for shared ancestry. | [Huber 1996](https://doi.org/10.1016/s0006-3495%2896%2979552-8) | Core | Literature |
| **Adaptive multilevel splitting (AMS)** | Estimate small first-hit probabilities by selecting paths | Report independent-run uncertainty and sensitivity to the score function. | [Cérou 2007](https://doi.org/10.1080/07362990601139628) | Core | Literature |
| **Milestoning** | Build long passage times from local interface transitions | Check the entrance distribution and memory at milestones. | [Faradjian 2004](https://doi.org/10.1063/1.1738640) | External | Literature |
| **Hyperdynamics** | Accelerate escape by lifting basin interiors | A boost near the dividing surface can bias the rate. | [Voter 1997](https://doi.org/10.1103/physrevlett.78.3908) | Core | Literature |
| **Parallel replica dynamics** | Speed up a metastable exit using independent replicas | Verify decorrelation and quasi-stationary initialization before accumulating times. | [Voter 1998](https://doi.org/10.1103/physrevb.57.r13985) | Core | Literature |
| **Freidlin–Wentzell action** | Approximate weak-noise escape routes and exponential rates | Check the small-noise regime. An action alone does not fix the prefactor. | [Freidlin 2012](https://doi.org/10.1007/978-3-642-25847-3_10) | Theory | Literature |
