# Statistical biology and biophysics

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Birth–death process** | Integer populations changing one individual at a time | Extinction requires a genuine absorbing boundary. | [Allen 2010](https://doi.org/10.1201/b12537) | Core | `birth_death_rates` |
| **Galton–Watson branching** | Independent offspring counts in discrete generations | The extinction probability is the smallest generating-function fixed point in [0,1]. | [Athreya 1972](https://doi.org/10.1007/978-3-642-65371-1_1) | Core | Literature |
| **Wright–Fisher process** | Frequency fluctuations under whole-generation replacement | At neutrality, mean frequency is conserved across replicates. | [Alexandre 2025](https://doi.org/10.1016/j.jtbi.2024.112030) | Core | Literature |
| **Moran process** | One replacement event at a time in a fixed population | Specify the event clock before comparing drift with Wright–Fisher. | [Moran 1958](https://doi.org/10.1017/s0305004100033193) | Core | `moran_rates` |
| **Kimura diffusion** | Continuum frequency distribution for large populations | Account for probability accumulating at fixation boundaries. | [Kimura 1955](https://doi.org/10.2307/2405476) | External | Literature |
| **Kingman coalescent** | Backward random genealogies under pairwise mergers | Frequent multiple mergers invalidate the binary limit. | [Kingman 1982](https://doi.org/10.1016/0304-4149%2882%2990011-4) | External | Literature |
| **Demographic quasi-cycles** | Noisy oscillations around a stable population fixed point | Compare the fluctuation spectrum with the deterministic linear modes. | [McKane 2005](https://doi.org/10.1103/physrevlett.94.218102) | Theory | Literature |
| **Population WKB approximation** | Asymptotic escape or extinction exponents | Match the approximation to the discrete boundary layer. | [Assaf 2017](https://doi.org/10.1088/1751-8121/aa669a) | Theory | Literature |
| **Two-state switching and count production** | Intermittent output and overdispersed counts | Compare dwell statistics and autocorrelation as well as the count histogram. | [Peccoud 1995](https://doi.org/10.1006/tpbi.1995.1027) | Core | Literature |
| **Intrinsic and extrinsic noise decomposition** | Separate shared and independent fluctuations in paired signals | Interpret covariance only under matched responses and conditional independence. | [Elowitz 2002](https://doi.org/10.1126/science.1070919) | Theory | Literature |
| **Chemical Langevin equation (CLE)** | Diffusion approximation to noisy reaction counts | Low counts and absorbing boundaries can invalidate Gaussian increments. | [Gillespie 2000](https://doi.org/10.1063/1.481811) | Core | Literature |
| **System-size expansion and linear noise approximation (LNA)** | Leading Gaussian fluctuations about a macroscopic trajectory | Check the covariance against jump simulations near bifurcations. | [Van Kampen 2007](https://doi.org/10.1016/b978-044452965-7/50013-1) | Theory | Literature |
| **Moment closure** | Truncate the hierarchy for means and covariances | Compare closure orders and check positivity of the covariance. | [Grima 2012](https://doi.org/10.1063/1.3702848) | Core | Literature |
| **Stochastic averaging and hybrid simulation** | Separate fast continuous fluctuations from slow discrete changes | Check that the fast subsystem relaxes before typical slow events. | [Schnoerr 2017](https://doi.org/10.1088/1751-8121/aa54d9) | Core | Literature |
| **Reaction–diffusion master equation (RDME)** | Spatial populations with local transitions and lattice hopping | Mesh refinement can change encounter rates. Check the modeling scale. | [Hellander 2012](https://doi.org/10.1137/110832148) | External | Literature |
| **Stochastic ion-channel gating** | A finite number of randomly switching channels | Gaussian approximations can violate the allowed open fraction. | [Fox 1994](https://doi.org/10.1103/physreve.49.3421) | External | Literature |
| **Shot-noise neuron model** | Threshold crossings driven by discrete impulses | A diffusion limit can erase rare large pulses. | [Stein 1965](https://doi.org/10.1016/s0006-3495%2865%2986709-1) | External | Literature |
| **Noisy integrate-and-fire model** | First-passage spike times with reset | Specify the reset and refractory rules and test timing bias. | [Gerstner 2002](https://doi.org/10.1017/cbo9780511815706) | External | Literature |
| **Motor cycles with internal states** | Stepping, stalls and fluxes of a molecular motor | Resolve backward steps and hidden cycles when interpreting stall. | [Jülicher 1997](https://doi.org/10.1103/revmodphys.69.1269) | Core | Literature |
| **Flashing and rocking ratchets** | Directed motion in time-dependent asymmetric landscapes | At thermal equilibrium a static periodic potential has zero sustained current. | [Reimann 2002](https://doi.org/10.1016/s0370-1573%2801%2900081-3) | Core | Literature |
| **Single-molecule hidden-state inference** | Infer conformational switching from noisy time traces | Check missed fast transitions against the exposure time. | [McKinney 2006](https://doi.org/10.1529/biophysj.106.082487) | External | Literature |
| **Markov state models (MSM)** | Coarse-grain trajectories into metastable kinetic states | Check implied timescales across lag choices and test multistep predictions. | [Prinz 2011](https://doi.org/10.1063/1.3565032) | External | Literature |
