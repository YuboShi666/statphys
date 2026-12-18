# Changelog

## 0.1.1

Initial source release.

- Added `constrained_glauber` in sweep units and `cone_delta_energy` for single-site proposals.
- Compared three XY update rules, the explicit mirror Hamiltonian and two warm-up windows.
- Paired basic implementations with solver examples in the bilingual gallery and added method references.
- Added an exact finite-size check for periodic Ising correlations and an analytic colloid comparison.
- Documented the installation, benchmark, security and release procedures. Added source, wheel, example and documentation checks.

### Core functionality included in this release

- Simulate interacting systems using coupled Langevin dynamics, spin models and stochastic processes.
- Combine noise, boundary maps and explicit integrators in custom time loops.
- Use the C++17 kernels for built-in systems or opt into Numba compilation for custom equations.
- Measure observables online, run independent replicas and compare numerical results with published examples.
- Build the searchable English and Chinese guides locally from this checkout.

See [installation](README.md#install-and-verify), [the component map](docs/architecture.md) and [the MIT License](LICENSE).
