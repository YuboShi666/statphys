# StatPhys documentation

Developed by **Yubo Shi** with [OpenAI Codex](https://openai.com/codex/). The [three-page introduction](statphys.pdf) for v0.1.1
includes a custom drift, a time-step study on a 4,096-site ring and a comparison
with the fitted colloid diffusion law. The HTML build uses the bundled PDF.

The documentation workflow builds the guide from a reviewed snapshot of this repository.
Record the exact documentation revision separately from the package tag when
publishing documentation updates. The guide reads the developer names and
version from `pyproject.toml`. Keep the citation and introduction version current.

[Installation](en/install.rst) · [Quickstart](../examples/high_dimension.py) · [Applications](applications/README.md) · [Methods atlas](methods/README.md) · [中文快速入门](zh/quickstart.rst)

Follow the [local build instructions](#build-the-guide-from-this-checkout) for the interactive guide. The site includes English and Chinese tutorials, runnable recipes, paper comparisons and a searchable API reference.

The [simulation gallery](../examples/gallery.py) starts from a physical result. Select a figure for runnable Python, an interpretation and the related API. The [solver guide](en/choose.rst) starts from a physical question. Press `/` in the built site to find a function or topic. Use the methods filter to distinguish callable APIs from literature entries.

## Compare the solver with its basic steps

The 14 recipes and five gallery pages each contain two independent code blocks.
The [source index](../examples/README.md) maps scripts to the methods they illustrate.
The five research applications include a second implementation of the primary observable.
See [initial-state and time-step controls](en/xy-study.rst) for a small reproducible XY study.

To revise a lesson, edit `examples/basic.py` and `docs/_support/lessons.py`, then run
`python docs/_support/lessons.py` to refresh the repository index. After the HTML build
run `python tools/check_examples.py` to compare the rendered blocks with the sources
and execute the examples in a temporary directory. This requires the plot extra.

## Build a custom simulation

The [component map](architecture.md) describes the simulation modules. [Write a time loop](en/components.rst) or [run the complete example](../examples/custom_steps.py) to compare an explicit loop with a streamed solver on the same random sequence.

For a custom equation, install `python -m pip install -e ".[jit]"` in the checkout. The [compiled force example](../examples/compiled_force.py) checks the NumPy reference and reports first-call and warm CPU timings separately. See the [compiler guide](en/components.rst#compile-your-equation-on-the-cpu) or [中文说明](zh/components.rst).

## Choose a representation

Let N count sites, d count components at each site, P count independent realizations and M count noise drivers. In a coupled simulation the drift or force sees the entire configuration. Increasing P improves replication. It does not create interactions.

| Problem | State and interface | Storage and limits |
| --- | --- | --- |
| Thermal chain or directed graph | `coupled_langevin` with a periodic ring `(N,)` or sparse springs `(N,d)` | Native CPU, final state and online moments. Optional scalar traces. |
| Nonlinear overdamped or inertial motion | `overdamped`, `underdamped`, `coupled_langevin` with `force(t, x)` | Array-valued force on the entire state. Use `stride` for snapshots or online observables for long runs. |
| Exponential memory | `generalized` on a lattice such as `(128,128)` | One auxiliary force per coordinate. Arbitrary history kernels can cost more. |
| Multiplicative noise | `solve_vector` on `(P,N)` with `diagonal=True` | Euler and Heun accept coupled amplitudes. Milstein requires local amplitudes, independent drivers and an explicit derivative. |
| Shared noise | `solve_vector` or `solve_system` with sparse `(N,M)` diffusion | Use a sparse factor directly. A separate dense driver covariance can dominate memory. |
| Exact discrete transport | `jump_process`, integer state `(N,)` and sparse channel changes | `store=False` integrates residence times. Every event still scans all hazards. |
| Approximate transport | `tau_leap` with sparse channel changes | Output axes are time, replica, coordinate. Check bounds and refine the step. |
| Sampling configurations | `metropolis_hastings` on a joint array | Use `store=False` with scalar observables. Check mixing and independent starts. |
| Interacting spins | `sample_ising` and `Langevin` with `NonreciprocalXY` | Spatial dimensions are physical sites. [Compare independent replicas](computation.md#independent-replicas) before averaging. |
| Free motion | `brownian` or `random_walk` with `dimensions=N` | Isotropic independent paths. For coupled coordinates supply a drift to a vector solver. |

See [eight examples](../examples/high_dimension.py) and the [million-coordinate benchmark](../examples/coupled_chain.py). A million doubles need 7.63 MiB, while a dense matrix of that order needs 7.28 TiB. Start with sparse or local interactions. Check stability, thermalization, autocorrelations and time-step bias before scaling up.

## Build the guide from this checkout

From the repository root in a Python 3.12 virtual environment with a C++17 compiler, run

```sh
python -m pip install -e ".[plot]" -r docs/requirements.txt
python -m sphinx -E -W --keep-going -b html docs docs/_build/html
python tools/check_docs.py
python -m http.server 8000 --directory docs/_build/html --bind 127.0.0.1
```

Open [English quickstart](http://127.0.0.1:8000/en/quickstart.html) or [中文快速入门](http://127.0.0.1:8000/zh/quickstart.html). Use Ctrl+C to stop the local server. [Build notes](building.rst) describe how to update the sources. No public deployment is required.
