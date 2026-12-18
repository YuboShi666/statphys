# Langevin solvers

For large interacting systems, start with the [solver guide](README.md) and [coupled examples](../examples/high_dimension.py).

See [coupled diffusions and memory](coupled_memory.md) for exact linear transitions, multi-exponential baths, general scalar kernels and fractional friction. The functions below retain their original callback and array conventions.

## A thermal harmonic oscillator

```python
import numpy as np
from statphys import fast_langevin

r = fast_langevin("underdamped", np.zeros(1024), linear=-2, mass=2,
                  temperature=3, gamma=2, dt=0.01, steps=5000,
                  stride=100, workers=4, seed=42)
print(r.x.shape)  # (51, 1024)
print(r.x[-1].var(), r.v[-1].var())  # Both approach 1.5 at equilibrium
```

Time starts at zero. A trajectory contains times `t`, positions `x`, velocities `v` and auxiliary bath forces `bath`. Unused fields are None. The time axis precedes the shape of the scalar or array initial position `x0`. The native solver treats every array element as an independent path. Initial velocities `v0` and bath forces `bath0` broadcast to that shape.

## Native models

For the three mechanical models use $F(x)=b+ax+cx^3$. The coefficients `bias`, `linear` and `cubic` default to zero. Use linear = −k for a harmonic trap or linear = 1 and cubic = −1 for a double well. Write $Q=k_B T$. The defaults for temperature, k_b, gamma and mass are one. The default v0 is zero. Friction gamma has units of mass per time. Zero temperature is allowed.

| Model | Evolution | Integrator and options |
|---|---|---|
| overdamped | $dx=Fdt/\gamma+\sqrt{2Q/\gamma}\,dW$ | Euler–Maruyama |
| underdamped | $dx=vdt,\ m\,dv=(F-\gamma v)dt+\sqrt{2\gamma Q}\,dW$ | BAOAB splitting |
| generalized | $dx=vdt,\ m\,dv=(F+z)dt$ | Single exponential kernel, requires tau |
| ou | $dx=r(\mu-x)dt+\sqrt{2D}\,dW$ | Exact Gaussian transition. Defaults are rate=1, mean=0, diffusion=1 |
| ito | $dx=axdt+\sigma x\,dW$ | Euler–Maruyama. Defaults are drift=0 and volatility=1 |
| stratonovich | $dx=axdt+\sigma x\circ dW$ | Stochastic Heun with the same options as ito |

For generalized dynamics the auxiliary force follows

$$dz=-(z+\gamma v)dt/\tau+\sqrt{2\gamma Q}\,dW/\tau.$$

Eliminating z gives $K(t)=\gamma e^{-t/\tau}/\tau$ for nonnegative t. Thermal initialization draws a zero-mean Gaussian force of variance $\gamma Q/\tau$, giving a noise covariance of $QK(|t-s|)$. Setting bath0 changes the initial law. The solver rotates velocity and bath force by a reversible half step on each side of an exact OU bath update.

With multiplicative noise the same coefficients can describe different processes under different conventions. For the geometric model, add $\sigma^2/2$ to the Stratonovich drift coefficient to obtain its equivalent Itô coefficient. Check convergence by halving the step. Resolve the inertial, memory and trap timescales. Explicit updates may diverge for steep nonlinear forces.

## Custom forces and noise

Python callbacks receive (t, x) and return a value broadcastable to x. They may couple coordinates. Noise components are independent. Treat the input as read-only.

```python
from statphys import (overdamped, underdamped, generalized,
                      ornstein_uhlenbeck, solve_langevin)

args = dict(dt=0.01, steps=1000, seed=7)
def force(t, x):
    return x - x**3 + 0.1*t

a = overdamped(force, 0., **args)
b = underdamped(force, 0., v0=1., **args)
c = generalized(force, 0., tau=0.5, **args)
d = ornstein_uhlenbeck(0., rate=2., diffusion=0.5, **args)
e = solve_langevin(lambda t, x: -x, lambda t, x: 0.3*x, 1.,
                   interpretation="stratonovich", **args)
```

The second callback of solve_langevin gives the amplitude multiplying dW. For the OU interface, diffusion denotes D.

## Performance and reproducibility

- The C++17 loop releases the GIL and distributes independent paths across workers. The default is one thread. A single path remains sequential.
- Stride defaults to one and must divide steps. With stride=steps only the initial and final frames remain. Each saved state variable needs about 8 × paths × frames bytes.
- With a fixed unsigned 64-bit seed and the same build, changing worker count or output stride preserves common frames in fast_langevin. The native solver uses a separately seeded MT19937-64 generator per path. Python uses NumPy random numbers. Compare statistics across backends or different C++ standard libraries.
- Run `python examples/benchmark.py` at the repository root. The benchmark reports the median of five timed runs after warm-up, including random draws and output allocation.
