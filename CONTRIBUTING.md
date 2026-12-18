# Contributing to StatPhys

StatPhys focuses on high-dimensional classical stochastic models. Use English for code, tests, documentation and commit messages. Keep the existing translated guides in sync when editing user-facing examples.

## Set up a checkout

Use a fresh virtual environment with Python 3.12 and a C++17 compiler. From the repository root, activate the environment and run

```sh
python -m pip install -e ".[plot,jit]"
python tools/check_install.py
python -m unittest discover -s tests
```

For a base installation use `python -m pip install -e .`. Optional dependency tests may skip. Rebuild the extension after changing C++ sources. See the [component map](docs/architecture.md) for the solver layout and the [documentation build](docs/README.md) for local previews.

## Propose a change

- Start a branch from `main`. Describe the physical problem, conventions and assumptions. Include a small runnable example for a new public interface.
- Add a deterministic test or a seeded statistical check with a justified tolerance. For time integrators, check an analytic limit or convergence under refinement. For stochastic backends, use shared increments where possible.
- For performance changes, report the workload, hardware, software versions, thread settings and numerical differences. Record compilation time separately from repeated runs.
- Open a pull request with the commands you ran and any untested platforms. Keep private data, credentials and unpublished research material out of examples and logs.

## Rights and attribution

Submit only material you have the right to contribute. Original contributions are offered under the [MIT License](LICENSE). Identify any third-party material, its origin, version and applicable license. Preserve required notices and update [third-party notices](THIRD_PARTY_NOTICES.md) if the distributed contents change.

Cite the sources of physical models and reference data. Flag measurements read from figures and distinguish them from simulated results. Use [CITATION.cff](CITATION.cff) for the software citation.

Review the [code of conduct](CODE_OF_CONDUCT.md), [security policy](SECURITY.md)
and [data sources](docs/DATA.md). See the [benchmark protocol](benchmarks/README.md)
for timing conventions. Release maintainers can use the [release checklist](docs/RELEASING.md).
