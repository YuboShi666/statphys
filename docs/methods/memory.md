# Memory, anomalous transport and passage

[Atlas](README.md) · [Searchable CSV](catalog.csv) · [Bibliography](sources.md)

The last column names a public API, a worked example or a literature entry. Follow the author and year for a representative source.

| Method or model | When to use it | Assumption or diagnostic | Source | Strategy | StatPhys |
|---|---|---|---|---|---|
| **Nearest-neighbor random walk** | Unbiased lattice displacement in any dimension | After n independent steps the MSD is n times squared step length. | [Montroll 1965](https://doi.org/10.1063/1.1704269) | Core | `random_walk` |
| **Continuous-time random walk (CTRW)** | Separate a waiting-time law from a jump law | A diverging mean wait can cause aging and trajectory-to-trajectory variation. | [Montroll 1965](https://doi.org/10.1063/1.1704269) | Core | `continuous_time_random_walk` |
| **Persistent telegraph walk** | Alternating finite-speed motion with random reversals | Check the ballistic short-time regime before fitting diffusivity. | [Kac 1974](https://doi.org/10.1216/rmj-1974-4-3-497) | Core | `telegraph_walk` |
| **Fractional Brownian motion (fBm)** | Gaussian paths with correlated stationary increments | MSD scales as t^(2H). The path is generally non-Markovian. | [Mandelbrot 1968](https://doi.org/10.1137/1010093) | Core | `fractional_brownian` |
| **Fractional Gaussian noise (fGn)** | Long-range dependence or antipersistence in increments | Test increment covariance rather than the variance of integrated paths. | [Mandelbrot 1968](https://doi.org/10.1137/1010093) | Core | `fractional_gaussian_noise` |
| **Davies–Harte simulation** | Sample fractional Gaussian increments with FFT embedding | Check eigenvalues of the circulant embedding before sampling. | [Davies 1987](https://doi.org/10.1093/biomet/74.1.95) | External | `fractional_gaussian_noise` |
| **Chambers–Mallows–Stuck sampling** | Stable innovations for heavy-tailed jump processes | Specify the stable-law parameterization, especially near index one. | [Chambers 1976](https://doi.org/10.1080/01621459.1976.10480344) | External | Literature |
| **Lévy flight** | Unbounded heavy-tailed spatial jumps | Below stability index two use quantile widths or fractional moments. | [Metzler 2000](https://doi.org/10.1016/s0370-1573%2800%2900070-3) | Core | `levy_flight` |
| **Lévy walk** | Finite-speed transport with heavy-tailed run durations | Draw coupled durations and displacements and handle unfinished runs. | [Zaburdaev 2015](https://doi.org/10.1103/revmodphys.87.483) | Core | Literature |
| **Fractional diffusion equation** | Scaling limit of heavy-tailed waiting or jump laws | Choose temporal or spatial fractional operators from the underlying mechanism. | [Metzler 2000](https://doi.org/10.1016/s0370-1573%2800%2900070-3) | Theory | Literature |
| **Diffusing diffusivity** | Nearly linear MSD with non-Gaussian displacements | Test the evolving displacement distribution and diffusivity correlation. | [Chechkin 2017](https://doi.org/10.1103/physrevx.7.021002) | Core | Literature |
| **Stochastic resetting** | Search processes restarted at random times | Include return costs when comparing first-arrival times. | [Evans 2020](https://doi.org/10.1088/1751-8121/ab7cfe) | Core | `resetting_brownian` |
| **First-passage and survival analysis** | Distribution of the first target hit | Retain right-censored observations and check crossings missed between frames. | [Redner 2001](https://doi.org/10.1017/cbo9780511606014) | Core | `first_passage` |
| **Backward equation for exit times** | Mean time to an absorbing set | Test the generator equation Lu = −1 with the specified boundary values. | [Higham 2021](https://doi.org/10.1137/1.9781611976434) | External | `mean_first_passage` |
| **Kramers barrier crossing** | Escape rates for metastable wells driven by thermal noise | Check the barrier-to-temperature ratio and the friction regime. | [Hänggi 1990](https://doi.org/10.1103/revmodphys.62.251) | Core | Literature |
| **Stochastic resonance** | Noise-assisted synchronization with a weak periodic drive | Check spectral response across noise strengths and compare with no drive. | [Gammaitoni 1998](https://doi.org/10.1103/revmodphys.70.223) | Core | Literature |
| **Time-averaged MSD and ergodicity breaking** | Distinguish processes with similar ensemble scaling | Compare multiple record lengths and the distribution across paths. | [Schwarzl 2017](https://doi.org/10.1038/s41598-017-03712-x) | Core | `time_averaged_msd` |
