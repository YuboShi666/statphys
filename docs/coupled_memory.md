# Coupled diffusions and memory

[Home](../README.md) · [Random processes](processes.md) · [Langevin solvers](langevin.md) · [Example](../examples/coupled_memory.py) · [Benchmarks](../tools/benchmark_sde.py)

Use these CPU solvers for classical real-valued processes. All new callbacks take **`(x, t)`**. The earlier `sp.solve_system`, `sp.solve_langevin` and `sp.generalized` retain their `(t, x)` convention. Examples below use these imports.

```python
import numpy as np
import statphys as sp
```

| Equation | Function | Implementation |
|---|---|---|
| Scalar with polynomial drift and diffusion | `sp.sde.polynomial` | Native Euler–Maruyama, stochastic Heun or Milstein |
| Coupled linear system with constant noise | `sp.sde.linear` | Exact Gaussian transitions by default, optional Euler or Heun |
| Nonlinear system with matrix-valued noise | `sp.sde.solve_vector` | Vectorized Python callbacks with Euler or Heun |
| Free particle or harmonic oscillator with a sum of exponential memories | `sp.gle.prony` | Exact linear dynamics in an enlarged state space |
| Nonlinear force with a prescribed scalar kernel | `sp.gle.solve` | Causal midpoint discretization with direct or FFT convolution |
| Power-law memory | `sp.gle.fractional` | Same discretization with a finite cell average at the singularity |

## Polynomial equations

Use coefficients in increasing powers of $x$. For a noisy double well, the following Itô equation has drift $x-x^3$ and diffusion amplitude $0.4+0.2x$.

```python
r = sp.sde.polynomial([0., 1., 0., -1.], [0.4, 0.2], 0.,
                      method="milstein", dt=0.002, steps=2048, paths=1024,
                      stride=64, seed=591, workers=4)
print(r.x.shape, r.x[-1].mean())
```

The native solver uses Horner evaluation and the analytic diffusion derivative for scalar Milstein. Euler and Milstein interpret drift in the Itô sense. Heun uses Stratonovich drift with the same increment for prediction and correction. A scalar input denotes a constant polynomial. Use `sp.sde.solve` for other scalar callbacks. Test smaller steps for steep or superlinear coefficients. Explicit integration can diverge or produce misleading moments even for a well-defined continuous process.

## Vector equations

For $d$ state coordinates and $m$ drivers, the model is

$$dX=f(X,t)\,dt+G(X,t)\,dW, \qquad \mathbb E[dW\,dW^T]=R\,dt.$$

The local noise covariance per unit time is $G R G^T$. Supply the amplitude matrix as `diffusion` and the symmetric positive semidefinite matrix $R$ as `driver_cov`. Its default is the identity. Singular matrices are supported.

```python
def force(x, t):
    q, v = x.T
    return np.column_stack((v, -q - 0.5*v - 0.1*q**3))

def amplitude(x, t):
    g = np.zeros((len(x), 2, 2))
    g[:, 1, 0] = 0.6
    g[:, 1, 1] = 0.2*x[:, 0]
    return g

r = sp.sde.solve_vector(force, amplitude, [1., 0.],
                        driver_cov=[[1., 0.4], [0.4, 1.]],
                        dt=0.005, steps=1000, paths=256, stride=10,
                        method="euler", seed=19)
print(r.x.shape, r.x[-1, :, 0].var())
```

The state passed to callbacks has shape `(paths, d)` and is read-only. A shared drift has shape `(d,)` and a shared amplitude has shape `(d, m)`. Prepend a path axis for state-dependent arrays. A single `x0` vector broadcasts over paths, or specify a `(paths, d)` array. The returned trajectory has axes `(time, path, state)`. The scalar polynomial solver drops the final state axis.

Use `method="euler"` for Itô drift and `method="heun"` for Stratonovich drift. With general noncommuting noise, do not infer strong order one from the predictor-corrector structure. The scalar Milstein correction is insufficient in that case.

### Exact affine dynamics

For $f(X)=A X+c$ and constant amplitude $B$, use `sp.sde.linear(A, B, x0, bias=c, ...)`. The matrix $A$ may be nonsymmetric or singular. Stability at long times requires eigenvalues with negative real parts for convergence from arbitrary initial states to a unique attracting Gaussian law. Finite-time propagation also applies to free diffusion.

```python
A = np.array([[-0.55, 1.6], [-1.1, -0.4]])
B = np.array([[0.8, 0.0], [0.2, 0.55]])
R = np.array([[1., 0.5], [0.5, 1.]])
x0 = np.array([1., 0.])
out = sp.sde.linear(A, B, x0, driver_cov=R, dt=0.05, steps=160, paths=8192,
                    workers=4, store=False, seed=37)
F, u, Q = sp.sde.linear_transition(A, B, driver_cov=R, dt=out.t[-1])
print(out.mean[-1], F @ x0 + u)
print(out.covariance[-1], Q)
```

The exact transition is $X_{k+1}=F X_k+u+\eta_k$ with independent Gaussian innovations of covariance $Q$. For step $h$,

$$F=e^{Ah}, \quad u=\int_0^h e^{As}c\,ds, \quad Q=\int_0^h e^{As}B R B^T e^{A^Ts}\,ds.$$

A [Van Loan block exponential](https://doi.org/10.1109/TAC.1978.1101743) from SciPy evaluates these integrals without inverting $A$. For stiff systems the solver starts with a shorter interval, then doubles it using $Q_{2h}=Q_h+F_h Q_h F_h^T$. Setup involves dense matrix operations. The C++ kernel applies the resulting map path by path. Exact grid observations can still miss events between frames.

### Driving two solvers with common noise

Pass `noise=` in place of `seed=`. Use independent standard normal draws with the following shapes.

| Solver | Shape | Mapping to innovations |
|---|---|---|
| `polynomial` | `(steps, paths)` | Multiply by $\sqrt{h}$ |
| `solve_vector`, Euler or Heun `linear` | `(steps, paths, m)` | Apply $\sqrt{h} R^{1/2}$ |
| Exact `linear` | `(steps, paths, d)` | Apply $Q^{1/2}$ |

Both matrix roots are the symmetric positive semidefinite roots. A single continuous driver can generate a full-rank finite-time covariance, as in integrated Brownian motion. Exact innovations and Brownian increments generally correspond to different path functionals. To check strong errors, couple the Brownian increments explicitly, or compare native and callback versions of the same discretization on identical draws.

## Parallel trajectories and online moments

The native solvers `polynomial`, `linear` and `prony` accept `workers` and `store`. Choose a positive thread count, up to 256. One worker is the default. Keep BLAS threads at one when measuring simultaneous trajectories. A small number of short paths can run faster with a single worker.

- Each path has its own MT19937-64 engine, seeded by a SplitMix64 permutation of the root key and path index. A [128-strip Ziggurat sampler](https://doi.org/10.18637/jss.v005.i08) transforms engine bits to Gaussian draws. A fixed seed and build reproduce paths across worker counts. Changing stride preserves common frames. Different platforms or library versions can change floating-point results.
- With `store=True`, the output contains time zero and one frame per `stride` steps. The stride must divide the step count. For $P$ paths, $F$ frames and $d$ coordinates, the state data use $8FPd$ bytes.
- With `store=False`, each worker updates running means and centered cross-products per frame. Blocks merge in fixed path order. The returned `EnsembleMoments` stores `mean` with shape `(F,d)` and population `covariance` with shape `(F,d,d)`, including for $d=1$. The result uses $8F(d+d^2)$ bytes plus the time grid. Worker scratch space, explicitly supplied draws and initial states are separate. Full covariance can be expensive for large $d$.
- `variance` gives the covariance diagonal. For independent identically distributed paths, `sem` equals $\sqrt{\mathrm{variance}/(P-1)}$ for $P>1$. This is one standard error of the ensemble mean at each time. It excludes systematic bias and correlations between saved times. Shared forcing across paths can invalidate this error estimate.

## Memory friction

The scalar generalized Langevin equation uses a history starting at zero,

$$\dot x=v, \qquad m\dot v=F(x,t)-\int_0^t K(t-s)v(s)\,ds+\eta(t).$$

For an equilibrium bath, the zero-mean Gaussian thermal force obeys $\langle\eta(t)\eta(s)\rangle=k_B T K(|t-s|)$. The system initial condition is controlled separately. To prepare thermal equilibrium, sample the initial velocity with variance $k_B T/m$ and the position from the equilibrium law of the potential when it exists.

### Positive exponential modes

```python
modes = dict(gamma=[0.8, 0.3], tau=[0.5, 0.9])
r = sp.gle.prony(1., 0., **modes, stiffness=0.4, mass=1.2, temperature=1.,
                 dt=0.05, steps=400, paths=1024, workers=4, seed=83)
print(r.x.shape, r.v.shape, r.bath.shape)
```

For force `bias - stiffness*x`, `prony` uses the exact affine solver in the state $(x,v,z_1,\ldots,z_M)$. For positive strengths $\gamma_j$ and relaxation times $\tau_j$,

$$K(t)=\sum_j \frac{\gamma_j}{\tau_j} e^{-t/\tau_j}, \qquad
dz_j=-\frac{z_j+\gamma_j v}{\tau_j}\,dt+\frac{\sqrt{2 k_B T\gamma_j}}{\tau_j}\,dW_j.$$

The total bath force on the particle is $\sum_j z_j$. Each auxiliary mode starts independently at thermal variance $k_B T\gamma_j/\tau_j$ unless `bath0` specifies the initial mode forces. Setting them all to zero produces a transient. The equilibrium embedding also provides a colored-noise thermostat for a classical oscillator. The choice of artificial thermostat parameters affects time correlations. Under `store=False` the state order above determines the mean and covariance axes.

### Sampled kernels and nonlinear forces

```python
def force(x, t):
    return -0.4*x - 0.05*x**3

def kernel(t):
    return sp.gle.prony_kernel(t, gamma=[0.8, 0.3], tau=[0.5, 0.9])

r = sp.gle.solve(force, 1., kernel=kernel, dt=0.02, steps=2048,
                 paths=64, mass=1.2, stride=8, method="fft", seed=7)
print(r.x[-1].mean(), r.v[-1].var())
```

Supply a callable of physical nonnegative lags, or a vector of `steps` kernel values starting at zero. At positive temperature the kernel must define a valid covariance for [Gaussian synthesis](processes.md#custom-gaussian-records). A callable can provide additional lags if the initial circulant embedding is indefinite. For short records the sampler also supports dense fallback. A valid finite covariance can still lack an admissible embedding within the search limit. For measured or nonthermal noise, provide `random_force` of shape `(steps, paths)` in **force units**. This replaces the thermal drive. Omit the seed in that case.

The algorithm predicts the midpoint position by a half drift. With $u_i=(v_i+v_{i+1})/2$, the impulse update is

$$m(v_{i+1}-v_i)=h(F_{i+1/2}+\eta_i)
-h^2\left[\tfrac12 K_0 u_i+\sum_{j<i}K_{i-j}u_j\right],\qquad x_{i+1}=x_i+h u_i.$$

The diagonal term is solved implicitly. The same cell convention is used for friction and thermal covariance. `method="direct"` evaluates all previous contributions in $O(PN^2)$ work. `method="fft"` advances the left half of each interval before adding its history to the right half by convolution. This preserves causality and takes $O(PN\log^2 N)$ work with direct blocks of up to 64 steps. The default `"auto"` switches to the FFT above 512 steps. Both retain $O(PN)$ history and drive data even at large output stride. For a large linear problem with few exponential modes, use `prony` to avoid the full history.

### Fractional friction

```python
v0 = np.random.default_rng(11).normal(size=2048)
r = sp.gle.fractional(0., 0., v0, alpha=0.5, gamma=1., temperature=1.,
                      dt=0.025, steps=320, paths=len(v0), seed=131)
print((r.v*r.v[0]).mean(axis=1)[::40])
```

The kernel is $K(t)=\gamma t^{-\alpha}/\Gamma(1-\alpha)$ with $0<\alpha<1$. Averaging over both time cells gives

$$K_k=\frac{\gamma h^{-\alpha}}{\Gamma(3-\alpha)}
\left(|k+1|^{2-\alpha}-2|k|^{2-\alpha}+|k-1|^{2-\alpha}\right).$$

This finite value at zero lag integrates the singularity. The thermal force has the correlation structure of fractional Gaussian noise with $H=1-\alpha/2$. The friction term remains essential to the equilibrium response. Use `sp.fractional_brownian` for a prescribed fractional Brownian path.

## Physical checks

Run `python examples/coupled_memory.py` with the plot extra to reproduce the [vector figure](coupled_memory.pdf).

![Ensemble means, covariance, fractional velocity correlations and convergence of the memory solver](coupled_memory.png)

- Panels (a) and (b) compare 8,192 paths with the exact mean and the covariance computed independently from the stationary Lyapunov equation. The common drift matrix is nonsymmetric. Open symbols are simulation results and curves are analytic predictions.
- Panel (c) compares the equilibrium velocity correlation at unit mass, thermal energy and friction with the Mittag-Leffler law $E_{3/2}(-t^{3/2})$ at $\alpha=1/2$. The example evaluates its series on a short time interval. Error bars in (a) and (c) are one standard error across independent paths.
- Panel (d) compares the zero-temperature midpoint scheme with the exact two-mode embedding at $t=2$. The fitted orders are 1.999 for position and 1.990 for velocity. This is a deterministic convergence check. Stochastic strong convergence requires a separate coupling of the noise across grids.

The tests also propagate a Cholesky factor of the joint input covariance through the discrete free-particle GLE. This checks the velocity variance and the stationarity of its covariance without Monte Carlo uncertainty.

## CPU benchmark

Run [the benchmark script](../tools/benchmark_sde.py) from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/benchmark_sde.py
```

Each result is the median of five timed calls after one warm-up, including random draws and output allocation. Scalar and vector SDEs use 1,024 paths, 2,048 steps and stride 64. The memory comparison uses 32 paths and 4,096 steps. Native and NumPy paths use different random generators. The regression tests supply identical innovations for pathwise comparisons. The direct and FFT convolutions use the same force records.

### One measured run

An AMD EPYC 9V45 Linux instance with four CPUs of quota, GCC 14.2, CPython 3.12, NumPy 2.3.5 and SciPy 1.17.0 gave the following medians. BLAS used one thread. These ratios describe the script's specific path counts, equations and output settings.

| Task | NumPy callback | Native, one worker | Native, four workers | NumPy time / four-worker time |
|---|---:|---:|---:|---:|
| Double well with multiplicative noise, Milstein | 56.45 ms | 25.32 ms | 7.74 ms | 7.29× |
| Two coupled coordinates, Euler | 64.10 ms | 40.94 ms | 10.71 ms | 5.99× |

For the same two-coordinate process, exact transitions took 13.31 ms with full output and 13.97 ms with online moments, both using four workers. The returned state arrays occupied 540,672 bytes. The mean and covariance arrays occupied 1,584 bytes. These figures exclude the shared time grid and temporary workspace.

The fractional GLE took 127.47 ms with direct history summation and 50.66 ms with causal FFT blocks, a 2.52× ratio. The maximum absolute discrepancy over all positions and velocities was $1.87\times 10^{-14}$. This measures agreement between discretizations on the same grid. The continuum error still depends on the time step.
