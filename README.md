# StatPhys

**StatPhys is a high-performance Python library for classical stochastic dynamics, interacting many-body systems and nonequilibrium statistical physics.** Use C++17 kernels for built-in models or compose a simulation from individual steps in Python.

[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10%E2%80%933.14-35678f)](pyproject.toml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-28547a)](src/statphys/backends/cpp)
[![MIT](https://img.shields.io/badge/License-MIT-19816b)](LICENSE)
[![Version 0.1.1](https://img.shields.io/badge/Version-0.1.1-65549a)](docs/releases/v0.1.1.md)

Developed by **Yubo Shi** with [OpenAI Codex](https://openai.com/codex/) · [Software introduction (PDF)](docs/statphys.pdf) · [Cite StatPhys](CITATION.cff)

[Installation](#install-and-verify) · [Quick start](#quick-start) · [Basic steps and solvers](#basic-steps-and-solvers) · [Examples](examples/README.md) · [Methods](#choose-an-entry-point) · [Performance](#performance) · [Documentation](docs/README.md) · [中文指南](docs/zh/quickstart.rst)

| [Coupled Langevin dynamics](examples/coupled_chain.py) | [Vision-cone XY dynamics](examples/vision_cone.py) |
| --- | --- |
| ![Displacements of 128 coupled oscillators](docs/_data/chain.png) | ![Spin angles, magnetization and vortices](docs/vision_cone.png) |

[What changed in 0.1.1](docs/releases/v0.1.1.md) · [Featured Research](#featured-research) · [Research data and licenses](docs/DATA.md)

## Install and verify

Use a clean environment with CPython 3.10–3.14, Git, Python development headers and a C++17 compiler. The command below builds the native extension from the **v0.1.1 Git tag** and requires repository access. Authenticate Git first if the repository is private.

```sh
python -m pip install "statphys @ git+https://github.com/YuboShi666/statphys.git@v0.1.1"
python -c "import statphys as sp; print(sp.__version__)"
```

To work with examples, figures and tests, use a checkout instead.

```sh
git clone --branch v0.1.1 --depth 1 https://github.com/YuboShi666/statphys.git
cd statphys
python -m pip install -e ".[plot]"
python tools/check_install.py
python -m unittest discover -s tests
```

For compiler setup on Linux, macOS or Windows, see [installation notes](docs/en/install.rst). Use the [local build instructions](docs/README.md#build-the-guide-from-this-checkout) to browse the bilingual documentation.

## Quick start

Evolve 4,096 interacting coordinates on a periodic chain. The solver updates the whole state and accumulates position and velocity moments online.

```python
import numpy as np
import statphys as sp

springs = sp.SpringNetwork.ring(coupling=1., pinning=1.)
run = sp.coupled_langevin(springs, np.zeros(4096), dt=.02, burn_in=500,
                           steps=500, stride=50, temperature=1., seed=42)
print(run.backend, run.final_x.shape, run.moments["x2"].mean)
```

The sites are neighbors on one periodic chain. The equilibrium mean square approaches `1/sqrt(5)` for a long chain. This short run gives about 0.451. Only the final state and online statistics are retained. Change the length to `1_000_000` or run `python examples/coupled_chain.py --sites 1000000` and repeat with `--backend numpy` to compare the same noise.

For directed interactions pass a sparse weight matrix to `sp.SpringNetwork`. For nonlinear forces supply a function of time and the full state. See [solver selection and storage](docs/README.md) before choosing a noise matrix or recording trajectories.

## Basic steps and solvers

The same noise and time grid drive these two versions of an overdamped harmonic system. Each coordinate starts at zero. The basic loop exposes the drift and noise increment. The solver manages the time loop.

```python
import numpy as np
import statphys as sp

x0 = np.zeros(4096)
dt, steps, seed = 0.01, 100, 42
method = sp.integrators.EulerMaruyama()
noise = sp.noise.Wiener(seed=seed)

x = x0.copy()
for _ in range(steps):
    dW = noise.increment(dt, x.shape)
    x = method.step(x, drift=-x, diffusion=0.5, dt=dt, dW=dW)

run = sp.solve(lambda t, x: -x, 0.5, x0, dt=dt, steps=steps, seed=seed)
np.testing.assert_allclose(x, run.final_x, rtol=1e-12, atol=1e-12)
```

See [how to write a custom loop](docs/en/components.rst), [the basic implementations](examples/basic.py) and the [paired example index](examples/README.md). The index includes sources for each method.

## Featured Research

**[Hamiltonian description of non-reciprocal interactions](https://doi.org/10.1038/s41567-026-03317-0)**

Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov. *Nature Physics* **22**, 1350–1359 (2026).

Can single-spin Monte Carlo recover the magnetization of Langevin dynamics when interactions are non-reciprocal? Start with the [explicit mirror spins](examples/basic.py), evaluate Eq. (6) with `sp.cone_delta_energy`, then run entire sweeps with [`sp.constrained_glauber`](examples/constrained_glauber.py).

[![Magnetization and specific heat of vision-cone XY spins under three update rules](docs/_data/glauber.png)](docs/applications/glauber.rst)

At T/J ≈ 0.79, the mean magnetization in the constrained simulation differs from the Langevin result by 0.0224. The selfish-energy update gives a difference of 0.1306. Markers show finite-time StatPhys runs on a 20 × 20 lattice. Dashed lines connect selected readings from the paper’s Fig. 3 on a 100 × 100 lattice ([CC BY 4.0, adaptation details](docs/DATA.md#xy-comparison)). Size and warm-up affect the comparison.

[Walkthrough and uncertainties](docs/applications/glauber.rst) · [BibTeX](docs/_data/Shi2026Hamiltonian.bib) · [arXiv](https://arxiv.org/abs/2505.05246) · [Research data](https://doi.org/10.5281/zenodo.19427734)

## Research applications

- **Active matter and critical spins.** Compare the [colloid mean squared displacement](docs/applications/howse.rst) with the fitted law and [Ising correlations](docs/applications/wolff.rst) with the exact result for each lattice size.
- **Molecular motors and thermal sampling.** Check the [current Fano factor](docs/applications/barato.rst) and the [BAOAB position variance](docs/applications/baoab.rst) against analytic predictions.

[Results and uncertainty](docs/applications/README.md) · [Data sources](docs/DATA.md) · [XY initial states and time-step study](examples/xy_study.py)

## Performance

For a 4,096-site BAOAB chain, the median time for 1,000 steps was **43.60 ms with the C++ backend** and **65.46 ms with NumPy**. At 65,536 sites the measured ratio fell from 1.50× to 1.15×. The final positions and velocities agreed for the same seed. These are five-run medians on one Linux x86-64 CPU. [Reproduce the measurements](benchmarks/README.md) or [inspect all timings](benchmarks/linux-x86_64.json).

## Compile a custom force on the CPU

Install the optional compiler from this checkout with `python -m pip install -e ".[jit]"`. Write a numerical function in Python and select `backend="numba"` to compile the equation and the integration loop.

```python
import numpy as np
import statphys as sp

def force(t, x):
    return x - x**3 + 0.2 * (np.roll(x, 1) + np.roll(x, -1) - 2*x)

result = sp.solve(force, 1., np.zeros(100_000), dt=.001, steps=1_000,
                  seed=42, backend="numba")
```

The first call compiles the function. Reuse it for long runs or scans with `args=(coupling,)` and `force(t, x, coupling)`. The same backend option works with `method.step`, `method.run` and `sp.coupled_langevin`. NumPy stays the default. See the [supported equations](docs/en/components.rst#compile-your-equation-on-the-cpu) and [reproducible timing example](examples/compiled_force.py).

[Stochastic simulation](docs/processes.md) · [Coupled SDEs and memory](docs/coupled_memory.md) · [Event dynamics](docs/event_currents.md) · [Statistical physics](docs/guide.md) · [Langevin solvers](docs/langevin.md) · [Figure style](docs/plotting.md)

## Generate a signal and check its covariance

For a damped oscillation with unit variance, compare the requested covariance at lag 0.5 with the value estimated from many paths.

```python
import numpy as np
import statphys as sp

dt = 0.05
def covariance(t):
    return np.exp(-0.35*t) * np.cos(2.5*t)

x = sp.noise.generate("covariance", samples=512, dt=dt, paths=4096,
                      covariance=covariance, seed=102)
print(covariance(10*dt), np.mean(x[0] * x[10]))

record = sp.analysis.TimeSeries(x[:, 0], dt=dt)
frequency, power = record.power_spectrum(segment=256)
print(frequency[power.argmax()])
```

Use an experimental trace in place of `x[:, 0]` for the same spectral analysis. The [simulation guide](docs/processes.md) explains the frequency units, boundary conditions and uncertainty estimates.

![Covariance, spectral density, persistent motion and strong convergence of two SDE integrators](docs/processes.png)

[Reproduce all four checks](examples/process_gallery.py) · [Vector figure](docs/processes.pdf)

## Simulate a coupled system without storing trajectories

The following nonreciprocal drift couples two coordinates. The Wiener drivers have correlation 0.5. Exact Gaussian transitions advance each path. The native CPU solver accumulates the ensemble mean and covariance at every saved time.

```python
import statphys as sp

stats = sp.sde.linear(
    drift=[[-0.55, 1.6], [-1.1, -0.4]],
    diffusion=[[0.8, 0.0], [0.2, 0.55]],
    driver_cov=[[1.0, 0.5], [0.5, 1.0]],
    x0=[1., 0.], dt=0.05, steps=160, paths=8192,
    workers=4, store=False, seed=37,
)
print(stats.mean[-1], stats.sem[-1], stats.covariance[-1])
```

[Check the exact moments, fractional velocity relaxation and memory discretization](docs/coupled_memory.md#physical-checks) · [Python example](examples/coupled_memory.py) · [Vector figure](docs/coupled_memory.pdf)

## Estimate a rare current on a driven ring

Count each clockwise jump as +1 and each reverse jump as −1. In 20 time units the expected net count is 20. To estimate the probability of reaching at least 70 net jumps at the final time, bias the dynamics toward a current of 3.5 and reweight every path.

```python
import numpy as np
import statphys as sp

r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
j = 3.5
s = np.log((j + np.sqrt(j*j + 8.))/4.)
tail = sp.current_tail(r, r-r.T, 0, 20., threshold=j, bias=s,
                       paths=12_000, workers=4, seed=483)
print(tail.probability, tail.sem, tail.effective_hits)
```

[Check against the exact probability](docs/event_currents.md#rare-currents) · [Reproduce the figure](examples/event_currents.py) · [Results at 24 thresholds](docs/current_tail.csv)

## Choose an entry point

| Question | Start with | Example |
|---|---|---|
| How do I prescribe noise correlations or a spectrum? | `noise.generate`, `GaussianNoise` | [Gaussian records](docs/processes.md#custom-gaussian-records) |
| How do I integrate multiplicative noise? | `sde.solve`, `convert_drift` | [Scalar SDEs](docs/processes.md#scalar-stochastic-equations) |
| How do I simulate correlated or state-dependent drivers? | `sde.solve_vector`, `sde.linear` | [Coupled equations](docs/coupled_memory.md#vector-equations) |
| How do I use an experimental memory kernel? | `gle.solve`, `gle.prony`, `gle.fractional` | [Memory friction](docs/coupled_memory.md#memory-friction) |
| How do I simulate arrivals and random walks? | `poisson_process`, `continuous_time_random_walk` | [Random clocks](docs/processes.md#random-clocks-and-motion) |
| How can I model event bursts or long holds? | `hawkes`, `semi_markov` | [Event clocks](docs/event_currents.md#event-clocks) |
| How do I simulate many jump trajectories? | `gillespie_ensemble`, `tau_leap` | [Jump dynamics](docs/event_currents.md#jump-dynamics) |
| How do I measure entropy under driving? | `protocol_gillespie`, `entropy_budget`, `hatano_sasa` | [Protocols](docs/event_currents.md#protocols-and-entropy) |
| Can I sample a custom density? | `metropolis_hastings` | [Sampling](docs/processes.md#sample-a-log-density) |
| How many independent observations do I have? | `analysis.TimeSeries` | [Diagnostics](docs/processes.md#time-series-diagnostics) |
| Has the initial state stopped affecting the data? | `replica_scan`, `XYResult.block_means` | [Independent replicas](docs/computation.md#independent-replicas) |
| How does a vision cone change alignment? | `NonreciprocalXY`, `Langevin`, `cone_monte_carlo` | [Matched noise](examples/vision_cone.py) |
| How can I simulate jumps or fixation? | `gillespie`, `moran_rates`, `committor` | [Jump experiments](docs/computation.md#finite-state-experiments) |
| How are discrete levels populated? | `microcanonical`, `canonical`, `grand_canonical` | [Two-level system](examples/physics.py) |
| How far do independent walkers travel? | `random_walk`, `brownian`, `msd` | [Transport](examples/physics.py) |
| How do friction and memory affect motion? | `fast_langevin`, `generalized` | [Solvers](docs/langevin.md) |
| How does size shift a transition? | `ising_scan`, `crossings`, `plot_scan` | [Finite-size scan](examples/phase.py) |
| Can a stationary distribution carry a current? | `stationary`, `currents`, `entropy_production` | [Driven ring](examples/physics.py) |

The [atlas](docs/methods/README.md) also covers methods from the literature. Its status column identifies the APIs available in this repository.

## Vision-cone XY dynamics

Run an asymmetric spin lattice with the C++17 CPU solver. The full aperture is given in degrees. State arrays hold radians.

```python
import statphys as sp

model = sp.models.NonreciprocalXY(size=(64, 64), coupling=1., vision_angle=240)
solver = sp.Langevin(model, temperature=.5, dt=.001, backend="cpu")
result = solver.run(
    steps=4000, burn_in=1000, stride=20, seed=104,
    observables=["magnetization", "correlation", "entropy_production", "vortex_density"],
)
print(result.moments["magnetization"].mean)
result.plot().savefig("observables.pdf")  # requires the plot extra
```

The entropy observable is a lifted Euler path statistic. See the [model and estimator conventions](docs/vision_cone.md) before using it as a steady-state rate. The [computation guide](docs/computation.md) covers other models, optional libraries, parallel execution and benchmarks.

![XY spin orientations, magnetization and vortex density](docs/vision_cone.png)

[Reproduce this matched-noise comparison](examples/vision_cone.py) with `python examples/vision_cone.py`. It shows one pair of runs at temperature 0.42, step size 0.015 and final time 60. Each color represents an angle, and arrows show a subset of spins. The lower panels are time traces of the same pair.

## Equilibrium populations

```python
from statphys import canonical

# A nondegenerate ground state and a triply degenerate excited level
r = canonical([0, 2], temperature=1, degeneracies=[1, 3])
print(r.probabilities, r.log_z)
print(r.internal_energy, r.free_energy, r.entropy, r.heat_capacity)
print(r.mean([0, 1]))  # Total probability of the excited level
```

StatPhys uses reduced units with `k_b=1` by default. For joules and kelvin, set `k_b=1.380649e-23`. The canonical calculation subtracts the lowest energy before exponentiation and reports the natural logarithm of the partition function. Heat capacity assumes a temperature-independent spectrum.

## From a lattice to a finite-size scan

```python
import numpy as np
from statphys import sample_ising, block_sem

s = np.ones((8, 8), dtype=int)
run = sample_ising(s, temperature=3, coupling=1, field=0,
                   burn_in=500, samples=4000, interval=2, seed=42)
u = run.energy / s.size
print(u.mean(), block_sem(u, 100))
print(np.abs(run.magnetization).mean() / s.size)
print(run.heat_capacity_per_spin, run.susceptibility_per_spin)
```

The [enumeration example](examples/compare.py) checks all 16 states of the 2×2 lattice. The [scan example](examples/phase.py) compares three sizes using Wolff updates. The dashed line marks the exact infinite-lattice critical temperature.

![Energy, absolute magnetization, heat capacity and Binder cumulant for three square lattices](docs/ising.png)

## License and citation

Original StatPhys code, examples and documentation are available under the [MIT License](LICENSE). Keep the copyright and permission notice when distributing copies or substantial portions. See [third-party notices](THIRD_PARTY_NOTICES.md) for separately licensed material.

If StatPhys helps your research, please cite **Yubo Shi, StatPhys, version 0.1.1** and include the commit or build identifier you used. [CITATION.cff](CITATION.cff) provides machine-readable software metadata. Please also credit the papers behind the methods and measurements you use. For Hamiltonian embedding or constrained Glauber updates, cite [Shi et al. (2026)](#featured-research) ([BibTeX](docs/_data/Shi2026Hamiltonian.bib)). Academic citation is voluntary under MIT.

## Contributing

See the [contribution guide](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [security policy](SECURITY.md) and [changelog](CHANGELOG.md).
