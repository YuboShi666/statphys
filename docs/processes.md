# Simulating classical stochastic processes

[Home](../README.md) · [Numerical checks](../examples/process_gallery.py) · [Methods atlas](methods/README.md) · [Langevin dynamics](langevin.md)

Use Python 3.10 or later. Install with `python -m pip install -e ".[plot]"` from the repository root for the figures. The simulations require NumPy, SciPy and the bundled C++17 extension. Run the following examples in order.

```python
import numpy as np
import statphys as sp
```

**Data layout.** Noise generators return arrays of shape `(samples, paths)`, including the path axis for a single realization. The scalar grid processes below return `Trajectory` objects with `r.t` and `r.x`. Their first row is the initial state, so `steps` intervals give `steps + 1` rows at unit output stride. The older multidimensional walkers also have a spatial axis. Event paths use irregular times.

**Reproducibility.** Pass an integer seed to replay a call, or a NumPy generator to advance a stream across calls. Use `np.random.SeedSequence(seed).spawn(count)` for independent experiments. Record the package version, parameters, compiler and environment. RNG algorithms differ across kernels and C++ standard libraries can use different distribution transforms.

## Noise models

```python
pink = sp.noise.generate("powerlaw", exponent=1.5, low=0.5, high=100.,
                         samples=100_000, dt=0.001, paths=4, seed=71)
print(pink.shape)
```

| `kind` | Parameters | Interpretation |
|---|---|---|
| `white` | `mean`, `std` | Independent Gaussian values with per-sample standard deviation. Multiply standard normal draws by $\sqrt{dt}$ for Wiener increments. |
| `ou` | `rate`, `std`, `mean` | Stationary Ornstein–Uhlenbeck signal with covariance $\sigma^2 e^{-r\lvert\tau\rvert}$. Exact transitions. |
| `telegraph` | `rate`, `amplitude` | Stationary symmetric switching at rate $r$ in each direction. Correlations decay at $2r$. |
| `fluctuators` | `rates`, `amplitudes` | Sum of independent telegraph signals. |
| `powerlaw` | `exponent`, `low`, `high`, `std` | Periodic Gaussian signal with Fourier amplitudes proportional to $f^{-\alpha/2}$ in the selected band, DC removed. The RMS applies to the ensemble. |
| `fractional` | `hurst` | Fractional Gaussian increments of variance $dt^{2H}$ for $0<H<1$. Use `sp.fractional_brownian` for their integral. |
| `poisson` | `rate` | Independent counts in bins of width `dt`, including the first bin. |
| `shot` | `rate`, `decay`, `amplitude`, `initial` | Start at time zero with a specified signal. A pulse at $s$ adds $A e^{-d(t-s)}$ for $t\ge s$. The default start has a transient. |
| `correlated` | `covariance`, `mean` | Gaussian channels with a symmetric positive semidefinite channel covariance and independent times. Output adds a trailing channel axis. |
| `covariance` | `covariance`, `mean` | Nonperiodic Gaussian record from a stationary lag covariance. |
| `psd` | `psd`, `mean` | Periodic Gaussian record from a discrete one-sided power spectral density. |

## Custom Gaussian records

Use a time-domain covariance when the endpoints should have covariance $C((N-1)dt)$. Supply an array of $N$ values starting at zero lag or a vectorized function of nonnegative physical lags. Reuse a sampler to amortize its initial factorization.

```python
sampler = sp.GaussianNoise(2048, dt=0.02,
                           covariance=lambda t: np.exp(-t) * np.cos(3*t))
rng = np.random.default_rng(91)
x = sampler.sample(128, seed=rng, batch_size=16)
y = sampler.sample(128, seed=rng, batch_size=16)
print(sampler.method, x.shape, np.mean(x*y))
```

The default sampler embeds the Toeplitz covariance into a circulant matrix, draws filtered white noise and retains the requested window. A valid covariance can still have an indefinite embedding. When needed, a callable supplies additional lags for up to three doublings of the embedding length. The default then permits a dense symmetric eigenvalue decomposition up to 1,024 samples. Use `method="fft"` to require an embedding or `method="dense"` for a small reference calculation. The sampler accepts singular covariances and clips negative eigenvalues only at roundoff scale. `batch_size` limits temporary workspace. The full result still occupies $8NP$ bytes for $P$ paths.

For periodic synthesis, supply the expected one-sided periodogram at `np.fft.rfftfreq(N, dt)` in cycles per unit time. The frequency spacing is $\Delta f=1/(N\,dt)$. The ensemble variance at a fixed time is $\Delta f\sum_k S_k$. Each bin contributes once, including DC and the Nyquist bin for even $N$. A positive DC gives a random offset per path. Set DC to zero to fix the mean of every path.

```python
from scipy.signal import periodogram

n, dt = 512, 0.1
f = np.fft.rfftfreq(n, dt)
target = 0.1 + np.exp(-((f-1.2)/0.3)**2)
target[0] = 0.
x = sp.noise.generate("psd", samples=n, dt=dt, paths=1024, psd=target, seed=71)
freq, density = periodogram(x, fs=1/dt, axis=0, detrend=False)
print(x.var(), target.sum()/(n*dt))
print(freq[density.mean(axis=1).argmax()])
```

Compare ensemble-averaged raw periodograms with the supplied bins. Welch estimation smooths peaks and subtracts segment means by default. For a continuous physical spectrum, account for acquisition bandwidth, aliasing and bin widths before choosing discrete values. The sampler specifies a Gaussian law. Distinct non-Gaussian processes may share that same spectrum.

## Scalar stochastic equations

For [native polynomial SDEs, vector equations and memory kernels](coupled_memory.md), start with `sp.sde.polynomial`, `sp.sde.solve_vector`, `sp.sde.linear` or `sp.gle`.

The CPU solver integrates independent paths of $dX=a(X,t)\,dt+b(X,t)\,dW$. Supply constants or vectorized callbacks in **`(x, t)` order**. The earlier [Langevin solvers](langevin.md) and `solve_system` use `(t, x)`. Each scalar callback here receives a vector of path states and a scalar time. Return a scalar or one value per path.

```python
r = sp.sde.solve(drift=lambda x, t: 0.1*x,
                 diffusion=lambda x, t: 0.6*x, diffusion_dx=0.6,
                 x0=1., dt=0.001, steps=1000, paths=4096,
                 method="milstein", stride=100, seed=84)
print(r.x.shape, r.x[-1].mean(), np.exp(0.1))
```

- `"euler"` uses Euler–Maruyama with Itô drift. `"milstein"` also uses Itô drift. If `diffusion_dx` is omitted, it estimates $b\partial_x b$ by $[b(x+b\sqrt{dt},t)-b(x,t)]/\sqrt{dt}$.
- `"heun"` uses Stratonovich drift. For smooth scalar coefficients, $a_I=a_S+b\partial_x b/2$. Use `sp.convert_drift(a, b, db, source="stratonovich", target="ito")` to obtain an Itô callback.
- The fixed step controls discretization bias and stability. `stride` divides `steps` and changes only the saved frames. Setting `stride=steps` keeps both endpoints. The solver uses batched NumPy draws and Python callbacks. For built-in potentials see [compiled solvers](langevin.md).
- To compare two methods on the same Brownian path, supply **standard normals** of shape `(steps, paths)` through `noise=` and omit `seed`. For a step $k$ times longer, sum groups of $k$ normals and divide by $\sqrt{k}$. Colored drivers generally require a different model.

## Random clocks and motion

```python
# A Cox process conditional on piecewise constant random rates
latent = sp.ou_noise(1000, dt=0.02, rate=1., paths=64, seed=11)
counts = sp.poisson_process(1000, dt=0.02, rate=np.exp(latent), paths=64, seed=12)
print(counts.x[-1].mean())

# Arrival times from thinning with a known envelope
times = sp.poisson_arrivals(10., rate=lambda t: 2 + np.cos(t),
                            upper_bound=3., seed=13)
print(times[:3])

# A renewal walk with independent waits and jumps
walk = sp.continuous_time_random_walk(
    500, dt=0.1, paths=128, seed=14,
    waiting=lambda rng, n: rng.gamma(2., 0.5, n),
    jump=lambda rng, n: rng.choice([-1., 1.], n),
)
hits = sp.first_passage(walk.x, 5., dt=0.1)
print(np.mean(hits > 20.), sp.time_averaged_msd(walk.x[:, 0])[10])
```

| Function | Convention |
|---|---|
| `markov_chain(P, initial, steps=...)` | Row $i$ gives destination probabilities from state $i$. Start from an integer index or a probability vector. Each interval applies $P$ once. |
| `poisson_process` | Return cumulative counts from zero. Pass a scalar, per-bin or per-bin-per-path `rate`. Alternatively supply a nondecreasing `cumulative_rate` vector or callable on grid edges starting at zero. |
| `poisson_arrivals` | Return sorted times for a constant or bounded time-dependent rate. The caller must ensure the envelope holds everywhere. Validation checks only proposed times. |
| `compound_poisson` | Sum independent marks from `jump(rng, size)` over all arrivals. |
| `renewal_times`, `continuous_time_random_walk` | The clock starts with a fresh positive waiting time. Wait and jump callbacks return real vectors of the requested length. A jump at a grid time is visible in that frame. |
| `brownian_bridge` | Condition Brownian motion of increment variance $2D\,dt$ on `start` and `end`. |
| `resetting_brownian` | Instantaneous Poisson resets to `reset_to`. The final reset within a bin determines the elapsed diffusion time. |
| `telegraph_walk` | Start with either velocity $\pm v$ equally likely. Resolve all flips within each interval at rate $r$. |
| `jump_diffusion` | Add constant drift, Brownian diffusion and independent Gaussian marks at Poisson times. |

The event cap for thinning counts all candidates. It applies to all paths together for compound Poisson marks and separately per path for renewal walks, shot noise and telegraph walks. Exceeding a cap raises an exception.

## State-dependent events

See [event dynamics and rare currents](event_currents.md) for affine hazards, fixed-step tau-leaping, Hawkes events, semi-Markov dynamics and time-dependent protocols.

For a continuous-time chain on a finite network use [`sp.gillespie`](computation.md#finite-state-experiments). For integer state vectors define the change in each channel and the hazard at each state.

```python
path = sp.jump_process([0], [[1], [-1]], rates=lambda x: [2., x[0]],
                       t_end=1000., seed=18)
print(path.time_average(), path.at([0., 1., 1000.]))
```

Here a constant input competes with a departure rate proportional to the count. The stationary mean is 2. The direct method assumes rates remain constant between jumps. Assign zero rate to forbidden transitions. Signed states are permitted. Each event updates the state immediately. Use `time_average()` to weight states by residence time, including the final dwell. Averaging event rows weights fast states more heavily.

## Sample a log density

```python
chain = sp.metropolis_hastings(lambda x: -0.5 * (x @ x), [0., 0.],
                               scale=1.5, burn_in=500, samples=10_000, seed=3)
print(chain.acceptance, chain.samples.mean(axis=0))
```

The default proposal is an isotropic Gaussian random walk. For an asymmetric `proposal(rng, x)`, supply `log_proposal(destination, source)` for the Hastings correction. Otherwise symmetry is assumed. Use negative infinity for points outside the target support. The initial log density must be finite. Acceptance counts every proposal after burn-in and before thinning. Monte Carlo steps do not represent physical elapsed time.

## Time-series diagnostics

```python
values = sp.ou_noise(50_000, dt=0.1, rate=1., seed=13)[:, 0]
trace = sp.analysis.TimeSeries(values, dt=0.1)
print(trace.autocorrelation(max_lag=3))
print(trace.integrated_autocorrelation_time(), trace.effective_sample_size())
print(trace.stationarity(blocks=20, confidence=0.95))
freq, density = trace.power_spectrum(segment=1024)
trace.plot(ylabel="Signal").savefig("trace.pdf")  # plot extra
```

Pass any real, uniformly sampled one-dimensional record. For a saved simulation use the time **between saved frames**. The autocorrelation uses the available pair count. At lag $k$, `cross_correlation(x, y)` compares $x_i$ with $y_{i+k}$. Long lags have few pairs.

The integrated autocorrelation time convention is $\tau=dt\,(1/2+\sum_{k\ge1}\rho_k)$. The implementation uses a common denominator for sample covariances and truncates a monotone sequence of positive adjacent pair sums. White noise has $\tau=dt/2$. The effective sample size for the mean is $Ndt/(2\tau)$ and can exceed $N$ under anticorrelation. This Geyer estimator is motivated by stationary reversible chains. Check sensitivity to record length and independent replicates for driven or long-memory systems.

`stationarity()` reports the late minus early block mean and an approximate Welch confidence interval. It discards any leftover samples at the center. Choose blocks much longer than the correlation time so block means are approximately independent. An interval containing zero does not establish stationarity. Inspect variance, alternate initial states and longer burn-in as well.

`first_passage` detects the first **sampled** crossing, including equality. An unobserved hit returns infinity. The fraction with hit times greater than $t$ estimates survival through $t$ within the observation window. A finite grid can miss transient crossings. `time_averaged_msd` computes the average over all starting times of one scalar path. Compare its distribution across paths to investigate heterogeneity.

## Reproduce the checks

Run `python examples/process_gallery.py` with the plot extra to write [the vector figure](processes.pdf) and a PNG in the working directory.

![Three ensemble statistics and the step-size dependence of the strong error](processes.png)

The first two panels compare an ensemble covariance and a mean periodogram with their targets. Panel (c) uses the exact telegraph displacement variance $v^2[t+(e^{-2rt}-1)/(2r)]/r$ at $v=r=1$. Panel (d) uses 8,192 coupled paths of geometric Brownian motion at time 1. Over six step sizes from 1/8 to 1/256, the fitted log-log slopes of the mean absolute terminal error are 0.495 for Euler–Maruyama and 0.926 for derivative-free Milstein. The asymptotic orders for this smooth example are 1/2 and 1. These finite-grid estimates depend on the example, seed and fit range.

Run the [CPU benchmark](../tools/benchmark_processes.py) from the repository root with a single BLAS thread.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/benchmark_processes.py
```

The script reports the median of five runs after one warm-up. It compares a three-state chain over 20,000 updates for 128 paths against a NumPy loop with vectorized CDF searches. Since the random engines differ, it checks occupation fractions against the invariant law after discarding the first 100 frames. The Gaussian comparison includes both setup and 256 draws of length 512 with $C(t)=\exp(-|t|)$ and $dt=0.05$. The expected second moment is one. Timings depend on hardware, memory traffic, path count and library versions.

### One CPU measurement

A Linux run on an AMD EPYC 9V45 with CPython 3.12, GCC 14, NumPy 2.3.5 and SciPy 1.17.0 gave the following medians. The C++ kernels ran on one thread. The ratios apply only to these workloads and reference implementations.

| Workload | Reference | Alternative | Time ratio | Numerical check for the alternative |
|---|---:|---:|---:|---|
| Three-state chain | NumPy 102.42 ms | C++ 29.51 ms | 3.47× | Maximum absolute occupation error 0.000390 |
| Telegraph walk | NumPy 41.44 ms | C++ 10.31 ms | 4.02× | Final MSD 8.0563 ± 0.2557, exact 8.1120 |
| Exponential shot noise | NumPy and SciPy 21.27 ms | C++ 7.61 ms | 2.80× | Final mean 3.1163 ± 0.0275, exact 3.1250 |
| Gaussian covariance | Dense 33.30 ms | FFT embedding 5.61 ms | 5.94× | Second moment 0.9882, exact 1 |

The two event simulations each cover 2,048 independent paths, 512 intervals of length 0.04 and Poisson rate 2.5. The walk starts at zero with unit speed. The shot signal starts at zero with unit pulses and decay rate 0.8. The reference draws a Poisson count per bin and uniform times conditional on that count. The native code advances by exponential waiting times. Both allow multiple events per bin. The ± values are one standard error across paths for the terminal statistic, computed as the sample standard deviation divided by the square root of the path count. Repeated timing calls use the same seed and do not contribute independent samples.
