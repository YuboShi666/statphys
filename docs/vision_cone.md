# Nonreciprocal XY dynamics

[Home](../README.md) · [Example](../examples/vision_cone.py) · [Validation](../tests/test_xy.py) · [Backends](computation.md#execution)

## Teaching experiment

Start with the [torque and replica tutorial](en/xy-study.rst), the [basic steps](../examples/basic.py)
and [xy_study.py](../examples/xy_study.py). The example compares ordered and random starts
at two time steps for 240° and 360° cones. All observations come from the script.
[Loos et al. (2023)](https://doi.org/10.1103/PhysRevLett.130.198301) give the model background.

## Geometry and force

The lattice is periodic with shape `(rows, columns)`. Angles increase counterclockwise in radians from the positive horizontal axis. Every operation uses the following directions in the same order.

| Direction | Array displacement | Bond angle | Drive amplitude |
|---|---|---:|---:|
| Right | (0, +1) | 0 | +Aₓ |
| Up | (−1, 0) | π/2 | +Aᵧ |
| Left | (0, −1) | π | −Aₓ |
| Down | (+1, 0) | 3π/2 | −Aᵧ |

Let $j(i,d)$ be the neighbor of site $i$ in direction $d$. The outgoing coefficient is $B_{id}=J w_d g(\phi_d-\theta_i)$. The force and overdamped equation are

$$
F_i=\sum_d B_{id}\sin[\theta_{j(i,d)}-\theta_i+A_d\sin(\omega t)],\qquad
d\theta_i=\gamma^{-1}F_i\,dt+\sqrt{2 k_B T/\gamma}\,dW_i .
$$

* A hard cone has **full** aperture `vision_angle` in degrees, default 306°. A fraction of 0.85 of π as a half-angle corresponds to 306°. The gate is one strictly inside the cone. Ties at either boundary are excluded within a relative tolerance of 1e−15. At 360° all neighbors are included.
* The smooth gate is $g(u)=\exp(\alpha\cos u)$, without a normalization factor. At zero alpha it gives uniform weights. A hard aperture below 360° and a smooth gate cannot be combined.
* `weights` multiplies the four directions independently. `drive=(A_x, A_y, omega)` supplies phase amplitudes in radians and angular frequency. The time origin is the beginning of burn-in.

```python
import numpy as np
from scipy.special import jn_zeros
import statphys as sp

size = (64, 64)
hard = sp.NonreciprocalXY(size, vision_angle=240)
smooth = sp.NonreciprocalXY(size, alpha=1.)
driven = sp.NonreciprocalXY(size, vision_angle=315,
                            drive=(jn_zeros(0, 1)[0], 0., 20*np.pi))
anisotropic = sp.NonreciprocalXY(size, vision_angle=360, weights=(1., 10., -.9, 10.))

theta = hard.initial_state("random", seed=10)
print(hard.bonds(theta)[0, 0])  # outgoing coefficients at a single site
print(hard.torque(theta)[0, 0])
```

The `ordered`, `wave`, `block` and `vortex` initial patterns are deterministic. `random` draws independent uniform angles. `disordered` smooths the two spin components periodically and recovers their phase. Averaging wrapped angles directly can create an artificial preferred direction.

## Dynamics and sampling

```python
solver = sp.Langevin(smooth, dt=.005, temperature=.5, method="heun")
result = solver.run(2000, initial=theta, burn_in=500, stride=10, seed=4,
                    observables=("magnetization", "correlation", "vortex_density"))
print(result.t[0], result.t[-1], result.moments["magnetization"].mean)
result.plot().savefig("traces.pdf")
sp.visualization.plot_texture(result.final_angles).figure.savefig("spins.pdf")
```

The default Euler–Maruyama step and the Heun predictor both use the current force. Heun recomputes the gates and drive at the predicted configuration and next time, averages the two forces and uses the same noise increment once. Both update all sites synchronously. For comparisons, supply `noise` as independent **standard normals** of shape `(burn_in + steps, rows, columns)`. For strong convergence tests form each coarse Gaussian from a sum of fine Gaussians divided by the square root of the refinement factor.

`steps` counts production updates. `stride` must divide it exactly. The default `sample_at="end"` measures at the end of every stride, while `"start"` includes the first post-burn-in state. `t` includes burn-in time. The final state always follows the last update. Set `store=False` for only the final state and running moments. The variance uses the population denominator. Correlated samples require a separate uncertainty analysis. Use `block_samples` for consecutive observation windows and [independent replicas](computation.md#independent-replicas) to estimate uncertainty across trajectories.

## Observables

| Name | Definition |
|---|---|
| `magnetization` | Modulus of the spatial mean of the unit spins |
| `correlation` | Mean nearest-neighbor dot product over right and upper bonds |
| `vortex_density` | Mean absolute winding per plaquette |
| `directed_energy` | Total $-\sum_{i,d} B_{id}\cos(\theta_{j(i,d)}-\theta_i)$, excluding the phase drive |
| `column_x`, `column_y` | Components of the mean spin in the first column |
| `entropy_production` | Interval average of the Euler log path ratio described below |

`sp.XY(size).energy(theta)` counts an undirected pair once. Its value is half the directed sum for uniform reciprocal couplings. With angle-dependent or asymmetric interactions the directed alignment sum generally does **not** generate the torque. Its fluctuations do not in general give a thermodynamic heat capacity.

For spatial analysis use `sp.vortex_charge(theta)`, `sp.spin_correlation(theta)` and `sp.structure_factor(theta)`. The winding convention is counterclockwise with link angles wrapped to $[-\pi,\pi)$. Antipodal ties are ambiguous. The correlation is averaged over translations. The structure factor uses both Cartesian components and unshifted FFT order. Its sum equals the number of sites and its zero mode is $N m^2$ for the unconnected convention.

## Time reversal

For an undriven, positive-temperature Euler trajectory, let $h=\Delta t/\gamma$ and let $u_i$ be the increment **before** reducing the angle modulo $2\pi$. With $F'$ evaluated at the new state the per-step estimator is

$$
s=\frac{1}{4N k_B T h}\sum_i\left[(u_i+hF'_i)^2-(u_i-hF_i)^2\right].
$$

This uses the likelihood of the observed lifted increments for spin coordinates taken as even under path reversal. It retains winding information lost in wrapped angles. The output is the sum over all steps of an interval divided by its duration, in units of $k_B$ per spin per time. It may be negative over short intervals. An ensemble endpoint term is required for transient total entropy. Driven protocols require their own reversal. Heun, driven, zero-temperature and start-sampled rate requests are rejected.

Check this statistic against a reciprocal control, several time steps, longer burn-ins and independent initial conditions. Discontinuous gates need their own numerical convergence study. A time-step bias in the reciprocal control can persist at finite step size.

## Monte Carlo

Use the [constrained Glauber tutorial](applications/glauber.rst) for the mirror
constraint of [Shi et al., Eq. (6)](https://doi.org/10.1038/s41567-026-03317-0).
The paper uses a half-angle of 0.85π in Fig. 3, so the full aperture is 306°.
`sp.constrained_glauber` counts production, warm-up and stride in sweeps.

```python
model = sp.NonreciprocalXY((20, 20), vision_angle=306)
run = sp.constrained_glauber(model, .79, sweeps=1000, burn_in=500,
                             stride=10, delta=.1, seed=42)
print(run.moments["magnetization"].mean)
```

For individual attempts use the lower-level interface below.

```python
p = sp.cone_acceptance(hard, theta, (0, 0), proposal=1.2, temperature=.5, rule="joint")
mc = sp.cone_monte_carlo(hard, .5, steps=409600, initial=theta,
                         stride=4096, diff_max=np.pi/8, rule="averaged", seed=42)
```

Each step attempts a single uniformly chosen site. Time is measured in sweeps, so one unit is $N$ attempts. The proposal is uniform within ±`diff_max` of the old angle. At positive temperature in reduced units the acceptance is $1/(1+\exp(\Delta/T))$.

* `constrained` (also called `averaged`) uses the mean of the old and new outgoing coefficients multiplying the change in negative alignment.
* `selfish` changes the entire outgoing energy including the gate.
* `joint` adds changes on incoming bonds. Its increment equals the change in the full directed sum. For uniform reciprocal couplings this gives twice the usual XY Hamiltonian increment.

Only the joint rule generally samples the Boltzmann law of the directed sum. These are distinct dynamics. Compare observables in their own time and coupling conventions.

## Validation

The tests use a scalar neighbor loop on rectangular grids, both integration methods, shared innovations, an explicit boundary crossing, finite-difference forces in the reciprocal limit, joint acceptance from the global energy difference and block sizes incommensurate with sampling. At zero temperature, smooth-gate errors are compared with SciPy DOP853 over fixed physical time. The [matched-noise figure](vision_cone.png) shows one realization per model. It does not establish a phase boundary.

### Checking time-step sensitivity

Compare several step sizes over the same physical duration, including a reciprocal 360° control. Use independent replicas, vary the initial configuration and extend the burn-in before interpreting late-time averages. The [replica example](computation.md#independent-replicas) shows how to assign independent streams. Sampling errors alone cannot measure discretization bias or establish stationarity.
