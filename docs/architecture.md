# Simulation components

[Build a time loop](en/components.rst) · [Runnable example](../examples/custom_steps.py) · [Scale up](en/scaling.rst)

StatPhys provides composable steps and complete solvers for array-valued stochastic systems.

## What belongs where

| Package | Responsibility | Starting point |
| --- | --- | --- |
| `random` | Seed derivation for reproducible scans and native kernels | `spawn_seeds`, `streams` |
| `noise` | Stochastic inputs and streaming Wiener increments | `Wiener.increment`, `generate` |
| `integrators` | One explicit step or a complete integration | `EulerMaruyama`, `Heun`, `Milstein`, `solve` |
| `interactions` | Coupling laws evaluated on the current configuration | `SpringNetwork`, `phase_ring` |
| `boundary` | Coordinate maps | `periodic`, `reflect` |
| `operators` | Finite differences and ordered state updates | `periodic_laplacian`, `compose` |
| `observables` | Instantaneous measurements and online reduction | `phase_order`, `vortex_charge`, `OnlineObservables` |
| `dynamics` | Coupled, inertial, lattice and general SDE solvers | `coupled_langevin`, `Langevin`, `solve_system` |
| `sde`, `gle`, `processes`, `jump` | Ensemble, memory, continuous and discrete processes | `solve_vector`, `prony`, `brownian_bridge`, `jump_process` |
| `monte_carlo`, `models` | Samplers and built-in physical models | `metropolis_hastings`, `NonreciprocalXY` |
| `analysis` | Time series, correlations, parameter scans and replicas | `TimeSeries`, `replica_scan` |
| `visualization` | Plotting and publication styles | `paper_style`, `plot_texture` |
| `backends` | NumPy operations, C++ bindings, optional Numba kernels and CuPy selection | `array_module`, `solve(backend="numba")` |
| `core` | Numerical validation and shared trajectory types | `Trajectory` |

## Custom integration

1. Describe a state with an array. For independent replicas use separate streams or the batched `solve_vector` solver.
2. Choose a drift and a noise amplitude. The new `sp.solve`, `step` and `run` interfaces accept constants or functions of `(t, x)` for diagonal noise. A fixed matrix can couple several coordinates to the same Wiener driver. Set `diagonal=False` for this case.
3. Draw a single increment per step, with variance `dt` per driver. Use that same increment for prediction and correction. A supplied `increments` array already includes the square root of the time interval.
4. Apply optional `after_step(t, x)` at the end of every step. Combine maps in order with `operators.compose`. Write a manual loop for changes in state dimension.
5. Measure scalar observables at the end of each stride. Storage defaults to the final state and online moments. With `store=True`, the path also includes time zero. If a state contains N doubles and K snapshots are retained, the path alone requires 8NK bytes.

## Backend boundaries

The NumPy step interface supports arbitrary Python callbacks. The native C++ extension remains `statphys._native`. Only `backends.cpp` imports it, on demand. Its implementation files, headers and pybind11 bindings live together under `src/statphys/backends/cpp`. The CPU spring and XY solvers keep their native multi-step loops. The optional CUDA backend resolves CuPy only when requested by the array-based XY solver.

### Compiled custom equations

Install the `jit` extra and explicitly request `backend="numba"`. The optional `backends.numba` module compiles compatible user functions and CPU loops in nopython mode. Numerical parameters, including `args`, are runtime inputs. The bounded in-process cache keys on the callable objects and method. Numba specializes by input types and array ranks. Changing a global variable after compilation can leave the old value in the compiled code. Pass scan parameters in `args` instead.

- `sp.solve` and `method.run` advance as far as the next measurement, stored state or Python hook. With no hooks or samples the whole time loop can run in a single compiled call. A NumPy generator produces one Wiener increment per step. Use a separate generator per concurrent simulation.
- `method.step` uses the same formulas with caller-supplied increments. A manual loop keeps Python in control between steps. `sp.coupled_langevin` compiles custom forces in the overdamped and BAOAB loops, including the force evaluation across noise chunks.
- The compiler targets real array states and diagonal noise. Use NumPy for matrix diffusion, custom step objects and functions that depend on unsupported Python features. Unsupported compilation raises an error. Python observers, custom increment streams and `after_step` execute in their original order.

See the [equation and timing script](../examples/compiled_force.py) for a pathwise comparison including random number generation.

### CPU timing example

One Linux x86-64 run on an AMD EPYC 9V45 used CPython 3.12.14, NumPy 2.3.5 and Numba 0.68.1. Each driver ran in a fresh process on a 100,000-site double-well chain with `dt=0.001` and seed 42. The first Numba column includes compilation and one entire simulation. The remaining times are medians of three runs per backend, alternating run order. Each row compares equal step counts and noise within that row. Output checks run outside the timer.

| Driver | Steps | First Numba (s) | NumPy (s) | Warm Numba (s) | Warm speedup | Max absolute position difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `solve` | 1,000 | 3.254 | 5.735 | 1.498 | 3.83× | 6.66e-16 |
| `step` | 150 | 2.057 | 0.976 | 0.288 | 3.39× | 4.44e-16 |
| `overdamped` | 150 | 1.376 | 0.863 | 0.249 | 3.47× | 4.44e-16 |
| `underdamped` | 150 | 3.127 | 0.849 | 0.281 | 3.02× | 0 |

Run `python examples/compiled_force.py --sites 100000 --steps 1000 --repeats 3` for the first row. Set `--steps 150` and select `--driver step`, `--driver overdamped` or `--driver underdamped` for the others. The short runs cost more on their first compiled call than the NumPy reference. Timings depend on the equation, sampling schedule, machine and installed packages.

## Compatibility

The original root-level names and the `statphys.coupled`, `statphys.langevin` and `statphys.plotting` imports remain available. The `analysis` package exposes the original functions. Existing `sp.sde` and `sp.solve_vector` callbacks retain `(x, t)`. Their `noise` arrays contain standard normals. The new `increments` argument uses physical increments instead. The existing `sp.Langevin` class still solves XY lattices.

Run `python -m unittest discover -s tests` against an installed build. The component tests compare identical Wiener draws, test asymmetric couplings and verify online moments against stored paths.
