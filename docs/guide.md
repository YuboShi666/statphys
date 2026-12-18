# StatPhys user guide

Start with the [stochastic simulation guide](processes.md) for noise, random clocks, scalar SDEs, generic sampling and time-series analysis.

Run `python examples/physics.py` from the repository root for equilibrium, transport and driven-system examples. The default Boltzmann constant is one.

## Ensembles and occupations

| Available information | Function | Selected outputs |
|---|---|---|
| Shell center E and full width w | `microcanonical(energies, energy, width=w)` | Multiplicity, probabilities, internal energy and entropy |
| Fixed particle number and temperature | `canonical(energies, temperature)` | Log partition function, energy, Helmholtz free energy, entropy and heat capacity |
| Particle number at each many-body level, temperature and chemical potential | `grand_canonical(energies, particles, temperature, mu)` | Log grand partition function, grand potential, particle mean and variance, internal energy and entropy |

Supply positive integer multiplicities through `degeneracies` or list each microstate separately. The microcanonical shell is the closed interval [E−w/2, E+w/2]. Width zero requires an exact match. Microstates in the shell have equal probability, so level weights are proportional to degeneracy. The grand ensemble weights many-body states using E−μN. Check convergence if truncating the spectrum.

`fermi_dirac`, `bose_einstein` and `maxwell_boltzmann` take `(energies, temperature, mu=0, k_b=1)` and return mean occupations per single-particle state. The Bose function requires μ below all supplied energies. Treat a condensate separately. These occupation utilities are separate from the classical stochastic methods in the [atlas](methods/README.md).

## Stochastic transport

```python
import statphys as sp

r = sp.brownian(10000, paths=2000, dimensions=3, dt=.001,
                diffusion=.4, stride=100, workers=4, seed=19)
print(sp.msd(r.x)[-1], 6*.4*r.t[-1])
```

Walkers start at the origin. Position axes are (time, path, dimension). `msd` averages squared displacement from the initial frame across paths. Each lattice step picks an axis and a sign uniformly. The expected squared displacement is step count times length². Free Brownian motion gives 2dDt.

`stride` must divide `steps`. The lattice walk aggregates moves using multinomial counts. Brownian motion draws Gaussian increments directly on the output grid in C++. Changing stride changes the realization for a fixed seed. Sparse observations miss events such as an excursion across a barrier between frames. For inertia, forces, memory or multiplicative noise, see [Langevin solvers](langevin.md).

## Ising dynamics and finite-size diagnostics

Use a rectangular array of ±1 spins, at least 2×2. The sampler copies the initial state. The energy is $H=-J\\sum_{\\langle i,j\\rangle}s_i s_j-h\\sum_i s_i$. Each site contributes its right and down bonds with periodic boundaries. A size-two axis therefore gives two bonds between the same sites.

- `algorithm="glauber"` uses N random-site heat-bath proposals. `"kawasaki"` uses N lazy nearest-neighbor exchanges and conserves magnetization, so its measured magnetization variance vanishes. `"swendsen_wang"` resamples all ferromagnetic clusters at zero field. See [additional samplers](computation.md#sampling).
- The default Metropolis sweep chooses N sites with replacement. Each proposal has a 50% chance of doing nothing before the Metropolis test. This prevents a parity cycle for free spins.
- For zero field and positive coupling, `algorithm="wolff"` flips one cluster per update. Use this for equilibrium sampling. Cluster counts have no direct physical time calibration.
- Discard `burn_in` updates, then retain one observation every `interval` updates. The output stores total energy, signed total magnetization and the final lattice. Per-spin susceptibility uses the variance of signed total magnetization divided by N k_B T. Check equilibration with different initial states, seeds and burn-in lengths.
- `block_sem` uses at least two equal complete blocks. Increase block length until the estimated error stabilizes while retaining enough blocks to estimate the variance.

Install the plot extra and run `python examples/phase.py`. It writes ising.pdf, ising.png and one CSV per lattice size to the current directory. Repeating the run overwrites these outputs.

![Finite-size Ising scan](ising.png)

Each temperature starts independently at J=1 and zero field, discards 500 clusters and records 8,000 more. The dashed reference is the infinite-lattice critical temperature 2/ln(1+√2). CSV columns energy, abs_m, heat_capacity and susceptibility are per spin. The energy standard error uses block means.

`binder_cumulant(m)` returns 1−⟨m⁴⟩/(3⟨m²⟩²). `crossings(t, a, b)` finds all isolated intersections on an increasing grid by linear interpolation. Multiple crossings or none are possible. Finite size, temperature resolution and sampling noise affect the result. Use repeated samples and a size extrapolation for precision estimates.

`autocorrelation(x)` subtracts the mean, zero-pads and uses an FFT. At lag k it divides by N−k pairs and by default normalizes to unit zero-lag value. Long lags have fewer pairs. `spatial_correlation(field)` averages over translations on a periodic lattice and by default subtracts each configuration's spatial mean before correlating. For an ensemble-connected estimate, average the outputs with `connected=False` and then subtract the squared ensemble mean for a homogeneous system.

## Continuous-time master equations

```python
import statphys as sp

rates = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
p = sp.stationary(rates)
print(sp.currents(rates, p))
print(sp.entropy_production(rates, p))
print(sp.master_equation(rates, [1, 0, 0], [0, .5, 1]))
```

Use a finite time-independent matrix of rates from row i to column j with zero diagonal. `rate_matrix` builds the generator Q with zero row sums. Other functions take the original rates. Probabilities are row vectors with p(t)=p(0)exp(tQ). The dense exponential suits small to medium systems. A uniform grid reuses the propagator.

`stationary` requires one closed communicating class. `currents` returns antisymmetric net probability fluxes. The total entropy production rate sums k_B (a−b) ln(a/b) over unordered pairs, where a and b are opposite probability fluxes. Two zero fluxes contribute zero. A single zero gives infinity. The example has uniform stationary probabilities, circulating current 1/3 and entropy production rate ln 2.

## Parameter scans and plotting

```python
import statphys as sp

def evaluate(diffusion, *, seed):
    r = sp.brownian(100, paths=5000, dt=.01, stride=100,
                    diffusion=diffusion, seed=seed)
    return sp.msd(r.x)[-1]

print(sp.parameter_scan(evaluate, [.2, .5, 1.], seed=123, workers=3))
```

`parameter_scan` returns results in input order with independent child seeds. Threads work best for kernels that release the GIL. Usually parallelize just one of the outer scan and the inner simulation to avoid oversubscription. `plot_scan` accepts a data set containing a temperature field, an observable column, optional error column and optional Matplotlib axes. It returns the axes for custom annotations or export.
