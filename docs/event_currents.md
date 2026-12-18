# Event dynamics and rare currents

[Home](../README.md) · [Simulation guide](processes.md) · [Reproduce the figure](../examples/event_currents.py) · [Vector PDF](event_currents.pdf) · [Data](current_tail.csv)

Use finite-state rates with **source rows and destination columns**. The diagonal must be zero. `sp.rate_matrix` supplies the negative diagonal of the row generator $Q$. All times are in the same physical unit. The following examples share these imports.

```python
import numpy as np
import statphys as sp
```

| Experiment | Function | Main output |
|---|---|---|
| One finite-state path | `gillespie` | Event times, states and residence fractions |
| Independent finite-state replicas | `gillespie_ensemble` | Dwell times, event counts, additive observable and log weight per path |
| Integer-valued state and competing hazards | `jump_process` | Exact event times, states and channels |
| Many firings in a short interval | `tau_leap` | Approximate states on a uniform grid |
| Bursts and cross-excitation | `hawkes` | Marked events, integrated hazards and log likelihood |
| Nonexponential holding time | `semi_markov` | Renewal path with transition-dependent waits |
| Scheduled changes of rates | `protocol_gillespie` | Physical jumps and the stage of each event |
| Rare fluctuation of a jump current | `current_tail` | Reweighted finite-time probability with sampling diagnostics |

## Jump dynamics

### Many paths with one finite rate matrix

```python
r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
g = r-r.T  # +1 clockwise and -1 counterclockwise for these rates
sample = sp.gillespie_ensemble(r, 0, 20., increments=g, paths=8192,
                                workers=4, seed=100)
print(sample.occupation.mean(0), sample.current.mean())
print(sample.observable.var(ddof=1)/sample.end)
```

Start at an integer state or draw independently from a probability vector. Each path is simulated to time $T$ or held in an absorbing state through $T$. The C++ kernel accumulates residence times including the last unfinished hold. It returns arrays `initial`, `final`, `events`, `observable` and `log_weight` of length $P$ for $P$ paths. `dwell` has shape `(paths, states)`. Storage for the returned arrays is independent of event count. Use `gillespie` when the full time history is needed.

An observation combines a jump count with a time integral,

$$J_T=\sum_{i\to j}g_{ij}+\int_0^T v_{X_t}\,dt.$$

Pass the matrix $g$ as `increments` and vector $v$ as `state_values`. Both default to zero. `observable` is $J_T$, `current` is $J_T/T$, and `occupation` is the fraction of time in each state. A fixed seed and build preserve individual paths across worker counts. Each replica uses a path-indexed MT19937-64 stream. The default uses one worker. The event cap applies independently to each path. A cap violation raises an exception.

### State-dependent hazards

For a gas of 30 independent particles moving between two compartments, let each particle jump right at rate 0.5 and left at rate 1. The equilibrium mean populations are 20 and 10.

```python
rates = sp.AffineRates(bias=[0., 0.], linear=[[0.5, 0.], [0., 1.]])
path = sp.jump_process([30, 0], [[-1, 1], [1, -1]], rates, 500., seed=123)
print(path.time_average(), path.at(500.))
```

For $a(x)=b+A x$, `AffineRates` selects the native direct method. Each row of `changes` is the signed integer displacement of one channel. State updates use checked 64-bit integer arithmetic. Hazards and clocks use double precision. Design the hazards so forbidden transitions have zero rate. Negative hazards raise an error. An arbitrary Python callback `rates(x)` is also supported by `jump_process`. It must take a single state and return one nonnegative hazard per channel.

### Tau-leaping

```python
leap = sp.tau_leap([4000], [[-1]], sp.AffineRates([0.], [[1.]]),
                   dt=1/32, steps=32, paths=8192, stride=32, seed=102)
print(leap.x[-1].mean()/4000, (1-1/32)**32, np.exp(-1.))
```

Each step draws independent Poisson counts with means $a_j(x)\,dt$ using the state at the left endpoint. A callable receives `(paths, dimension)` states and returns `(paths, channels)` hazards or a common vector. A constant vector also works. Trajectory axes are `(time, path, dimension)`. The example has exact continuous-time survival $e^{-1}$. Freezing the hazards gives the discrete mean recursion $m_{k+1}=(1-dt)m_k$ away from a boundary.

Check a sequence of smaller steps. A leap crossing `lower_bound` (default zero) aborts the entire run. Clipping counts or discarding failed replicas can bias the law. Near depletion switch to the exact event method. Use `lower_bound=None` only for signed coordinates. The implementation uses fixed step sizes.

## Event clocks

### Exponential Hawkes process

```python
params = dict(baseline=[1., 0.1], branching=[[0.2, 0.1], [0.8, 0.1]], decay=0.7)
burst = sp.hawkes(8., **params, seed=711)
print(burst.counts(), sp.hawkes_mean(8., **params))
print(burst.log_likelihood)
```

For marked events the excitation matrix uses **target rows and source columns**. Mark $j$ adds $\beta A_{ij}$ to intensity $i$, with common decay $\beta$. For deterministic initial excess $z$,

$$\lambda_i(t)=\mu_i+z_i e^{-\beta t}+\beta\sum_{t_k<t} A_{i,m_k}e^{-\beta(t-t_k)}.$$

The C++ sampler competes a baseline Poisson clock with the inverse integrated hazard of the decaying excitation. Once an event occurs the mark is chosen from the pre-event intensities. Scalar inputs give a univariate process. Only nonnegative excitation is supported. A stationary subcritical law requires spectral radius below one. The default start has zero excess and is generally transient. `hawkes_mean` propagates the exact finite-time first moments with a block matrix exponential, including at criticality. High rates can exhaust `max_events`.

`t` and `marks` contain actual events. `pre_intensity` is the intensity of the observed mark just before its event. `rescaled_waits` contains the total integrated intensity over each completed wait. `tail` is the integral after the last event. The conditional marked log likelihood is the sum of the log pre-event intensities minus the complete compensator.

### Semi-Markov dynamics

```python
walk = sp.semi_markov([[0., 1.], [1., 0.]], 0, 5000.,
                      waiting=lambda rng, i, j: rng.gamma(2., (1+2*i)/2),
                      seed=9)
print(walk.occupation(), walk.counts())
```

The embedded chain chooses a destination from row $i$, then calls `waiting(rng, i, j)` for a strictly positive holding time. Start with a fresh wait at zero. A zero row means absorption. A self-transition renews the clock. Here the two states alternate, yet their residence fractions approach 1/4 and 3/4. Markov path entropy formulas do not account for these holding-time laws.

## Protocols and entropy

```python
from scipy.linalg import expm

stages = np.array([[[0., 1.], [3., 0.]], [[0., 2.], [1., 0.]],
                   [[0., 3.], [2., 0.]]])
widths = [0.4, 0.7, 1.]
p0 = sp.stationary(stages[0])
p1 = p0.copy()
for matrix, h in zip(stages, widths):
    p1 = p1 @ expm(h*sp.rate_matrix(matrix))

driven = sp.protocol_gillespie(stages, widths, p0, seed=4)
budget = sp.entropy_budget(driven, initial=p0, final=p1)
print(budget.system, budget.medium, budget.total, sp.hatano_sasa(driven))
```

Rates are piecewise constant on prescribed intervals. The exponential clock restarts at a rate change. Switches do not count as jumps. An absorbing state in one stage can become active later. A single event cap covers the full protocol.

For even states under reversal of the schedule, system entropy is $\log[p_0(X_0)/p_T(X_T)]$ and medium entropy is the sum of $\log(r_{ij}/r_{ji})$ at the rates of each jump. The two terms give total entropy in units of $k_B$. Interpret the medium term as a physical bath entropy only with appropriate local detailed balance. A missing reverse rate gives positive infinity. For homogeneous chains pass `entropy_budget(path, rates)` to use stationary endpoints. For transients use both actual ensemble laws, including the evolved final law.

For a switch from stage $a$ to $b$ at state $i$, `hatano_sasa` adds $\log[\pi_a(i)/\pi_b(i)]$ using the instantaneous stationary laws. These must have full support. To test $\langle e^{-Y}\rangle=1$, initialize from the stationary distribution of the first stage. $Y$ and total trajectory entropy are distinct observables.

## Rare currents

### Steady fluctuations

```python
stats = sp.current_statistics(r, g)
print(stats.mean, stats.variance_rate, sp.thermodynamic_uncertainty(r, g))
print(sp.jump_scgf(r, g, 0.25), sp.jump_rate_function(r, g, current=2.))
```

For irreducible finite networks the tilted operator has off-diagonal entries $r_{ij}e^{s g_{ij}}$ and diagonal $Q_{ii}+s v_i$. Its dominant eigenvalue $\psi(s)$ is the long-time scaled cumulant generating function with **positive** bias convention $\mathbb{E}[e^{sJ_T}]$. The tilt retains the original escape term. `current_statistics` uses a centered Poisson equation to compute $\psi'(0)$ and $\psi''(0)$, the limiting mean and variance of $J_T$ divided by $T$.

On a bidirectional network with antisymmetric jump increments and nonzero steady current, `thermodynamic_uncertainty` returns $\sigma\psi''(0)/\psi'(0)^2$, where $\sigma$ is the steady entropy production rate in units of $k_B$. The long-time lower bound is 2. In the example, clockwise and reverse counts have rates 2 and 1. The mean current is 1, variance rate is 3 and the ratio is $3\log 2$.

The generalized Doob transform uses the positive right eigenvector $h_s$ to form rates $r^s_{ij}=r_{ij}e^{s g_{ij}} h_s(j)/h_s(i)$. `doob_transform` reports these rates, the eigenvector, $\psi(s)$, the driven mean $j=\psi'(s)$ and $I(j)=s j-\psi(s)$. `jump_rate_function` solves for the bias at a requested interior current. Supply a finite `bracket` around the solution. Extreme tilts can be ill-conditioned. These dense spectral tools suit small networks.

### A finite-time probability near one in a billion

```python
from scipy.stats import skellam

j = 3.5
s = np.log((j+np.sqrt(j*j+8.))/4.)
result = sp.current_tail(r, g, 0, 20., threshold=j, bias=s,
                         paths=12_000, workers=4, seed=483)
print(result.probability, result.sem, result.effective_hits)
print(skellam.cdf(-70, 20., 40.))
```

The event is $J_T/T\ge 3.5$ at $T=20$, including net count 70. Use `side="below"` for an inclusive lower tail. The threshold concerns the final accumulated observable. First passage before the deadline is a different event. The ring has $\psi(s)=2(e^s-1)+(e^{-s}-1)$, so this bias sets the driven mean to the threshold. For a general model, inspect `doob_transform(...).current` when choosing a bias.

The simulator keeps the same initial law and changes the transition rates from $r$ to $u$. With total escape rates $r_i$ and $u_i$ and residence times $D_i$ the likelihood ratio is

$$\log W=\sum_{i\to j}\log(r_{ij}/u_{ij})+\sum_i D_i(u_i-r_i).$$

This includes the last censored interval. The finite-time estimate averages $W\mathbf{1}_{\mathrm{event}}$ over **all** paths. The long-time rate function alone does not give this probability. For a custom event use `gillespie_ensemble(..., proposal=u)` with identical directed support and call `importance_probability(mask, sample.log_weight)`. The sampling law must be the one used to construct the likelihood ratios.

`sem` is one sample standard deviation of the weighted contributions divided by the square root of the independent path count. `effective_hits` is the squared sum of contributions divided by the sum of their squares. Check weight concentration and repeat with different tilts. A run with zero hits returns zero estimate and undefined SEM. This does not establish a zero probability. For very small probabilities inspect `log_probability`.

Here 6,228 of 12,000 tilted paths meet the threshold, with 1,464 effective hits. The estimate is $(7.27\pm0.18)\times10^{-10}$. The exact probability is $7.465\times10^{-10}$ from the reversed Skellam lower tail. An independent check sums $P(N_-=m)P(N_+\ge m+70)$ over $m$.

## Reproduce the checks

Run `python examples/event_currents.py` with the plot extra. The script writes a PNG, a PDF and [the 24-threshold table](current_tail.csv) in the working directory.

![Two-channel Hawkes counts, tau-leap bias, driven rate function and reweighted current tails](event_currents.png)

Panel (a) compares 4,096 Hawkes paths with the exact mean from the empty initial history. Panel (b) uses 8,192 independent paths at each step size. Panel (c) compares the analytic ring rate function with tilted eigenpairs. Panel (d) uses independent seeds for 24 thresholds, with 12,000 trajectories per threshold. The largest absolute difference from the exact probability was 2.89 estimated standard errors at $j=3.3$. Error bars in (a), (b) and (d) are one standard error of the mean and can be smaller than a symbol.

## CPU benchmark

Run [the benchmark](../tools/benchmark_events.py) from the repository root with one BLAS thread.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/benchmark_events.py
```

One Linux run used an AMD EPYC 9V45 with a four-CPU quota, GCC 14.2, CPython 3.12 and NumPy 2.3.5. Times are medians of five calls after one warm-up, including allocation and random draws.

| Task | Reference | Native run | Statistic in native run |
|---|---:|---:|---:|
| Two compartments, 500 time units | Generic Python hazard callback 149.571 ms | Affine C++ 0.317 ms | Mean left population 20.020, stationary 20 |
| Ring, 2,048 paths of length 100 | Individual C++ paths 56.921 ms | Batch, one worker 12.804 ms | Mean current 0.9980, exact 1 |
| Same ring | Individual C++ paths 56.921 ms | Batch, four workers 4.114 ms | Mean current 0.9980, exact 1 |
| Scalar Hawkes, 5,000 time units | Python competing clocks 18.570 ms | C++ 1.374 ms | Integrated intensity per time 4.0001, stationary 4 |

The generic affine reference validates each callback result and displacement in Python. Both versions save the entire path. The ring reference constructs individual paths and reduces them in Python. The batch kernel accumulates totals during simulation. It reached 149 million events per second on four workers for this small network. The Hawkes comparison records every event. Different implementations draw different realizations at fixed horizons. Timing ratios depend on workload, machine and interfaces.
