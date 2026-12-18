# Computation guide

[Home](../README.md) · [XY conventions](vision_cone.md) · [Classical methods atlas](methods/README.md)

StatPhys uses reduced units with $k_B=1$ by default. The native extension owns the lattice and event loops. Model configuration, Python callbacks and analysis use NumPy and SciPy. Optional dependencies are imported only at the point of use.

## Execution

For XY dynamics select `backend="cpu"` for C++17 or `"numpy"` for a separate vector implementation. Both use float64. The experimental `"cuda"` implementation runs the vector operations through CuPy and requires a matching CuPy installation and a working device. It still dispatches steps from Python. Hardware parity tests skip when CUDA is unavailable. No implicit CPU fallback occurs.

Install the default build with `python -m pip install ".[plot]"`. To enable OpenMP in a **fresh** source tree with GCC and the OpenMP runtime, use

```sh
STATPHYS_OPENMP=1 CC=gcc CXX=g++ python -m pip install --no-cache-dir ".[plot]"
OMP_NUM_THREADS=4 python tools/benchmark_xy.py --side 512 --steps 40 --repeats 3
```

The benchmark compares medians after warm-up, including seeded noise and every tenth step's observations. It reports maximum wrapped phase deviation. For small arrays try `python tools/benchmark_xy.py`. Compiler options can be cached in old build directories. The benchmark prints whether OpenMP was compiled in. OpenMP parallelizes synchronous updates from 32,768 sites upwards. Keep the total number of threads across ranks, BLAS libraries and workers within available cores.

For long simulations `Langevin.run(..., store=False)` retains one final state and scalar moments. By default the standard-normal buffer is limited to 4096 steps and about 16 MiB, with at least one full lattice per chunk. State, scratch arrays and requested observables require additional space. For an independent-trajectory ensemble use `parameter_scan(fn, grid, seed=42, workers=4)`. Each grid position receives its own child seed via `fn(value, seed=...)`. Do not assume identical random streams across platforms, native standard libraries or devices.

## Independent replicas

`replica_scan(fn, grid, replicas=..., seed=..., workers=...)` calls `fn(point, seed=...)` with independent child seeds. Each call returns a mapping from names to finite real scalars or arrays. A grid point can be a tuple or a model. At each point the names and shapes must match across replicas. The returned list follows the input order.

```python
import statphys as sp

def measure(aperture, *, seed):
    model = sp.NonreciprocalXY((16, 16), vision_angle=aperture)
    solver = sp.Langevin(model, temperature=.5, dt=.01)
    run = solver.run(steps=1000, burn_in=500, stride=10, initial="random",
                     seed=seed, store=False, block_samples=50,
                     observables=["magnetization", "vortex_density", "entropy_production"])
    return run.block_means

results = sp.replica_scan(measure, [240, 360], replicas=8, seed=42, workers=2)
for r in results:
    print(r.point, r.mean["magnetization"], r.sem["magnetization"])
    print(measure(r.point, seed=r.seeds[0]))  # replay the first replica
```

Each run above records 100 observations in two consecutive blocks of 50. A block spans `block_samples * stride * dt` units of physical time. The block size must divide the observation count. With `store=False`, only the final configuration, online moments and requested block means survive each run. No restart occurs at a block boundary. The drive phase, random stream and interval accounting continue through each chunk.

`r.samples[name]` has shape `(replicas, ...)`. For the example this is `(8, 2)`. `mean` and `sem` reduce only the replica axis. The SEM is the sample standard deviation of replica estimates divided by the square root of the number of replicas, which must be at least two. Consecutive blocks share a trajectory. To estimate uncertainty in their difference, take the difference within each trajectory first and then compute the SEM across replicas.

The underlying `parameter_scan` assigns seeds in grid order with the replica index varying fastest. Reordering the grid or changing the replica count may change assigned seeds. A fixed root seed, grid and replica count reproduce the same child seeds regardless of the worker count. Use the supplied seed inside the callback and avoid shared mutable state. For paired controls pass both settings to one callback and return their difference. Do not pair unrelated runs by their position in the result list.

Check sensitivity to the initial state by repeating the comparison with random and aligned starts at the same physical times.

## Finite-state experiments

For [parallel Gillespie ensembles, protocol entropy and rare currents](event_currents.md), use the event guide.

Rate matrices supplied to public calls are nonnegative with zero diagonal and row-to-column transitions. `rate_matrix` constructs the signed generator internally used for propagation. `sp.gillespie` accepts a finite, time-independent network, including absorbing states. Use [`sp.jump_process`](processes.md#state-dependent-events) for integer state vectors with state-dependent rates. A path starts at time zero. Residence statistics include the final dwell. Exceeding `max_events` raises an error.

```python
import numpy as np
import statphys as sp

rates = np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0]])
p = sp.stationary(rates)
path = sp.gillespie(rates, p, 20_000., seed=439)
print(path.occupation(), path.counts())
print(sp.trajectory_entropy(path, rates)/path.end, np.log(2))
print(sp.jump_scgf(rates, rates-rates.T, bias=.25))

population = sp.moran_rates(40, fitness=1.2)
print(sp.committor(population, 0, 40)[1])  # fixation from one mutant
print(sp.mean_first_passage(population, [0, 40])[1])
```

* `trajectory_entropy` assumes even states and stationary endpoint laws unless both initial and final ensemble distributions are supplied. A missing reverse transition gives positive infinity.
* `edge_characteristic` counts the signed number of jumps across one edge. `jump_scgf` uses the leading eigenvalue for a real bias on jump increments in an irreducible network. Both leave escape rates unchanged. `phase_factor` instead tilts the diagonal by the imaginary state frequency.
* `birth_death_rates` and `moran_rates` build dense finite matrices for small populations. The Moran clock is attempted replacements per individual per time. `mean_first_passage` requires almost sure absorption. `committor` gives the probability of hitting the second set first.

## Noise and response

* For batched equations, correlated Wiener drivers and online covariance estimates see [coupled diffusions and memory](coupled_memory.md).
* `solve_system(f, G, x0, dt=..., steps=...)` uses a one-dimensional state vector and a matrix of diffusion columns, one per independent Wiener driver. Both callbacks take `(t, x)`. Euler uses Itô coefficients and Heun uses Stratonovich coefficients. The derivative-free `method="srk"` accepts a single Itô driver. The specialized [Langevin solvers](langevin.md) also include a one-exponential memory kernel.
* `fractional_gaussian_noise` uses circulant embedding and rejects a materially negative spectrum. Its integral `fractional_brownian` has variance $t^{2H}$. `levy_flight` uses symmetric stable increments. For index below two use characteristic functions or quantiles instead of a sample variance benchmark.
* `telegraph_noise` samples the exact transition law at observation times. `fluctuator_bath` superposes independent telegraph signals. `powerlaw_noise` generates periodic Gaussian series with zero DC and a band-limited power spectrum. Each function returns an array indexed by time and path. `noise_spectrum` is Welch's estimate for a single real record in cyclic frequency units.
* `step_response` uses the classical equilibrium fluctuation–dissipation relation for a conjugate step field. `green_kubo` integrates a supplied correlation from lag zero with a user-specified prefactor. `jarzynski` estimates free energy from work done on the system. `crooks_log_ratio` predicts the log ratio for conjugate protocols at a supplied free-energy difference.

## Collective motion

`kinetic_ising` uses random-site heat-bath updates with a dense zero-diagonal matrix. `kuramoto` accepts either a scalar mean-field strength or an explicit dense or sparse coupling matrix without extra normalization. In both models $J_{ij}$ transmits influence from $j$ to $i$. `heisenberg` samples unit vectors on the periodic square lattice using the exact conditional distribution at each selected site.

`active_particles` supports `kind="abp"`, `"rtp"` or `"aoup"`. All start with stationary propulsion and the same free covariance $\langle v(t)\cdot v(0)\rangle=v_{\rm rms}^2 e^{-r t}$. The recorded velocities are propulsions. Positions are unwrapped and advanced using the left endpoint. Refine the time step for transport estimates. `vicsek` uses periodic SciPy neighbor searches, includes self in the mean direction and moves along the new heading. Noise is the full width in radians of a centered uniform distribution.

## Sampling

`sample_ising` supports `metropolis`, `glauber`, `kawasaki`, `wolff` and `swendsen_wang`. See [sweep definitions](guide.md). `parallel_tempering` stores energy and magnetization by temperature, with attempted and accepted exchanges for neighboring pairs including burn-in. `wang_landau` assumes an even square periodic Ising lattice with unit coupling and zero field. Check `converged`, histogram quality and independent repetitions before interpreting its normalized density of states. A small final modification factor alone cannot establish accuracy.

## Optional integrations

| Pip extra | Public entry point | Purpose |
|---|---|---|
| `plot` | `sp.visualization.plot_texture`, `XYResult.plot` | Local Matplotlib style and editable plots |
| `data` | `sp.save_hdf5(path, result)` | Save XY observations and final angles to a new HDF5 file |
| `data` | `sp.graph_coupling(graph, nodes=order)` | NetworkX directed graph to a SciPy sparse matrix |
| `inference` | `sp.bar`, `sp.mbar` | PyMBAR two-state work estimates and multistate fits |
| `inference` | `sp.inference.ensemble_sample` | emcee ensemble sampler |
| `fftw` | `with sp.fftw():` | Scope a pyFFTW backend to SciPy FFT calls |
| `mpi` | `sp.mpi_scan(fn, grid, seed=42)` | Collective scan using mpi4py and an installed MPI runtime |

MPI callers supply the same ordered grid and seed on every rank. Results must be serializable and are returned to every rank. Prefer compact summaries for distributed work. Choose an appropriate CuPy distribution for the installed CUDA runtime separately.
