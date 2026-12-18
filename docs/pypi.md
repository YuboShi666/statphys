# StatPhys

StatPhys simulates high-dimensional classical stochastic systems. NumPy and SciPy handle arrays and sparse matrices. Compiled C++17 kernels accelerate selected trajectory, event and spin simulations.

## Installation

```sh
python -m pip install "statphys @ git+https://github.com/YuboShi666/statphys.git@v0.1.1"
```

Building from source requires Git, Python development headers and a C++17 compiler. For optional plotting and CPU compilation, install `python -m pip install -e ".[plot,jit]"` from a checkout. Select `backend="numba"` in `sp.solve` for diagonal noise on arrays or in `sp.coupled_langevin` for a custom force. The first call includes compilation.

## Start with 4,096 coupled coordinates

```python
import numpy as np
import statphys as sp

springs = sp.SpringNetwork.ring(coupling=1., pinning=1.)
run = sp.coupled_langevin(springs, np.zeros(4096), dt=.02, burn_in=500,
                           steps=500, stride=50, temperature=1., seed=42)
print(run.backend, run.final_x.shape, run.moments["x2"].mean)
```

The sites are neighbors on one periodic chain. The equilibrium mean square approaches `1/sqrt(5)` for a long chain. This short run gives about 0.451. Only the final state and online statistics are retained.

## Simulate a two-state process

The off-diagonal rates below describe transitions from state 0 to state 1
at rate 2 and the reverse at rate 1. The long-time occupation fractions
approach one third and two thirds.

```python
import statphys as sp

path = sp.gillespie([[0, 2], [1, 0]], initial=0, t_end=1000, seed=1)
print(path.occupation())
```

The result is a time-weighted estimate from a single random trajectory.
Use longer observations or independent trajectories to assess uncertainty.

## License and citation

StatPhys is distributed under the MIT License. The wheel includes the license and third-party notices in its `.dist-info/licenses/` directory. When citing the software, please credit Yubo Shi and report the StatPhys version and build used for your results.
