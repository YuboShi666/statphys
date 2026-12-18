# Reproducing the chain benchmark

Use an installed StatPhys checkout with Python 3.12. Run from its root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/chain.py --sites 4096 65536 --repeats 5 --out local.json
```

Each case advances one periodic spring network using underdamped BAOAB.
The initial state is zero. All physical coefficients are one. The step is
0.02, with 500 thermalization steps and 500 measurement steps. The code
records scalar means every 50 steps. Each backend starts with the same
random seed (42). One call per backend warms up the implementation before
timing. Each timed pair alternates launch order. Timings include noise
generation and reduction, excluding imports, construction of the network
and validation. Repeated timings measure runtime variability on a single
noise sequence. They supply no independent physics samples.

## StatPhys 0.1.1 on Linux x86-64

AMD EPYC 9V45, GCC 14, C++17 with `-O3`, CPython 3.12.16, NumPy 2.5.5,
SciPy 1.18.1. Each thread setting above was one. Shared hardware can affect
timings. See [all ten pairs](linux-x86_64.json).

| Sites | Median NumPy | Median C++ CPU | Ratio of medians | Mean x² | Mean v² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 65.46 ms | 43.60 ms | 1.50× | 0.450965 | 1.000293 |
| 65,536 | 876.32 ms | 759.10 ms | 1.15× | 0.447284 | 0.997709 |

The script checks the final position and velocity arrays and online second
moments with absolute and relative tolerances of 1e-11. The maximum final
state difference was zero on this build. For long chains, continuous-time
equilibrium gives ⟨x²⟩ = 1/√5 and ⟨v²⟩ = 1. The short runs have sampling
error, possible initialization effects and finite-step bias. Test more
seeds and step sizes before interpreting a residual.

To measure one million sites, run
`python examples/coupled_chain.py --sites 1000000 --backend cpu`.
This adds a neighbor observable and reports a single wall time. Other
benchmarks cover [SDEs](../tools/benchmark_sde.py), [events](../tools/benchmark_events.py),
[stochastic processes](../tools/benchmark_processes.py) and
[XY spins](../tools/benchmark_xy.py). Measure each workload on its target hardware.
