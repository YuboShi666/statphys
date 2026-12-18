# Monte Carlo and equilibrium sampling

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Metropolis sampling** | Local moves under a Boltzmann target | The built-in Ising chain uses lazy random-site flips. Check for trapping. | [Metropolis 1953](https://doi.org/10.1063/1.1699114) | Core | `sample_ising` |
| **Metropolis–Hastings** | Sample a target using asymmetric proposals | Include the reverse-to-forward proposal ratio and verify state-space reachability. | [Hastings 1970](https://doi.org/10.1093/biomet/57.1.97) | Core | `metropolis_hastings` |
| **Gibbs sampler** | Update coordinates from full conditional distributions | Strong dependencies can require blocked updates. | [Geman 1984](https://doi.org/10.1109/tpami.1984.4767596) | Core | Literature |
| **Glauber spin flips** | Simulate nonconserved kinetic spin relaxation | Two chains with the same equilibrium law can have different relaxation times. | [Glauber 1963](https://doi.org/10.1063/1.1703954) | Core | `sample_ising` |
| **Kawasaki exchange** | Conserved lattice composition or spin transport | Verify constant total magnetization for exchange-only dynamics. | [Kawasaki 1966](https://doi.org/10.1103/physrev.150.285) | Core | `sample_ising` |
| **Bortz–Kalos–Lebowitz n-fold way** | Skip long sequences of rejected spin flips | Accumulate residence times for physical-time averages. | [Bortz 1975](https://doi.org/10.1016/0021-9991%2875%2990060-1) | Core | Literature |
| **Swendsen–Wang clusters** | Collective equilibrium updates using bond clusters | Check the bond representation for the actual couplings and field. | [Swendsen 1987](https://doi.org/10.1103/physrevlett.58.86) | Core | `sample_ising` |
| **Wolff single cluster** | Reduce critical slowing in a zero-field ferromagnet | One cluster update is a variable amount of work. Compare errors per second. | [Wolff 1989](https://doi.org/10.1103/physrevlett.62.361) | Core | `sample_ising` `ising_scan` |
| **Parallel tempering** | Mix separated basins via replica exchange | Track round trips across temperatures and overlap between neighboring replicas. | [Earl 2005](https://doi.org/10.1039/b509983h) | Core | `parallel_tempering` |
| **Multicanonical sampling** | Traverse coexistence barriers with energy weights | Undo bias before computing canonical observables. | [Berg 1991](https://doi.org/10.1016/0370-2693%2891%2991256-u) | Core | Literature |
| **Wang–Landau sampling** | Estimate a density of states by adapting energy weights | Test convergence beyond a flat visitation histogram. | [Wang 2001](https://doi.org/10.1103/physrevlett.86.2050) | Core | `wang_landau` |
| **Simulated annealing** | Find low-energy configurations with a cooling schedule | A cooling run does not directly provide equilibrium averages. | [Kirkpatrick 1983](https://doi.org/10.1126/science.220.4598.671) | Core | Literature |
| **Hamiltonian Monte Carlo (HMC)** | Explore a differentiable target by auxiliary momentum | Use a reversible volume-preserving numerical flow with acceptance correction. | [Duane 1987](https://doi.org/10.1016/0370-2693%2887%2991197-x) | External | Literature |
| **Metropolis-adjusted Langevin algorithm (MALA)** | Bias proposals using the log-density gradient | Include the asymmetric proposal correction. | [Roberts 1998](https://doi.org/10.1111/1467-9868.00123) | External | Literature |
| **Slice sampling** | Sample a target through random density-level sets | Check that the bracket explores the required slice. | [Neal 2003](https://doi.org/10.1214/aos/1056562461) | External | Literature |
| **Coupling from the past** | Draw exact stationary samples under suitable coalescence conditions | Certify coalescence for every possible starting state. | [Propp 1996](https://doi.org/10.1002/%28sici%291098-2418%28199608/09%299:1/2%3C223::aid-rsa14%3E3.0.co;2-o) | External | Literature |
