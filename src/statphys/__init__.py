"""High-dimensional stochastic dynamics and statistical physics."""
from importlib.metadata import version as _version

__version__ = _version("statphys")
from . import (
    analysis, backends, boundary, core, dynamics, equilibrium, gle, inference, integrators,
    interactions, jump, models, monte_carlo, observables, operators, random,
    noise, nonequilibrium, processes, rare_events, sde, visualization,
)
from .analysis import (
    MeanShift, ReplicaSummary, TimeSeries, autocorrelation, binder_cumulant,
    cross_correlation, crossings, first_passage, ising_scan, noise_spectrum, time_averaged_msd,
    parameter_scan, plot_scan, replica_scan, spatial_correlation, spin_correlation, structure_factor,
)
from .backends import (
    fftw, graph_coupling, mpi_scan, save_hdf5,
)
from .observables import OnlineMoments
from .integrators import solve
from .coupled import CoupledResult, SpringNetwork, coupled_langevin
from .dynamics import (
    Langevin, XYResult, solve_system,
)
from .ensemble import (
    Canonical, canonical,
)
from .gle import fractional as fractional_gle, prony as prony_gle, solve as solve_gle
from .ising import (
    IsingRun, block_sem, ising_energy, sample_ising,
)
from .jump import (
    AffineRates, HawkesPath, JumpEnsemble, JumpSummary, JumpTrajectory, ProtocolPath, SemiMarkovPath,
    gillespie_ensemble, hawkes, hawkes_mean, jump_process, protocol_gillespie,
    semi_markov, tau_leap,
)
from .kinetics import (
    currents, entropy_production, master_equation, rate_matrix, stationary,
)
from .langevin import (
    Trajectory, fast_langevin, generalized, ornstein_uhlenbeck, overdamped, solve_langevin,
    underdamped,
)
from .models import (
    NonreciprocalXY, XY, active_particles, birth_death_rates, moran_rates,
    heisenberg, kinetic_ising, kuramoto, vicsek,
    vortex_charge,
)
from .monte_carlo import (
    JumpPath, MCMCRun, cone_acceptance, cone_delta_energy, cone_monte_carlo,
    constrained_glauber, gillespie, metropolis_hastings,
    parallel_tempering, wang_landau,
)
from .noise import (
    GaussianNoise, correlated_noise, fluctuator_bath, fractional_brownian,
    fractional_gaussian_noise, gaussian_noise, levy_flight, ou_noise, poisson_noise,
    powerlaw_noise, shot_noise, telegraph_noise, white_noise,
)
from .nonequilibrium import (
    CurrentStatistics, DrivenProcess, EntropyBudget, crooks_log_ratio, current_statistics,
    detailed_balance, doob_transform, edge_characteristic, entropy_budget, green_kubo,
    hatano_sasa, jarzynski, jump_rate_function, jump_scgf, phase_factor, step_response,
    thermodynamic_uncertainty, tilted_generator, trajectory_entropy,
)
from .plotting import (
    panel_label, paper_legend, paper_style, style_axes,
)
from .processes import (
    brownian_bridge, compound_poisson, continuous_time_random_walk, jump_diffusion,
    markov_chain, poisson_arrivals, poisson_process, renewal_times, resetting_brownian,
    telegraph_walk,
)
from .rare_events import (
    ProbabilityEstimate, bar, committor, current_tail, importance_probability, mbar, mean_first_passage,
)
from .sde import (
    EnsembleMoments, convert_drift, linear as linear_sde, linear_transition,
    polynomial as polynomial_sde, solve as solve_sde, solve_vector,
)
from .statistics import (
    GrandCanonical, Microcanonical, bose_einstein, fermi_dirac, grand_canonical,
    maxwell_boltzmann, microcanonical,
)
from .transport import (
    brownian, msd, random_walk,
)

__all__ = [
    "boundary", "integrators", "interactions", "observables", "operators", "random", "solve",
    "CoupledResult", "SpringNetwork", "coupled_langevin",
    "ReplicaSummary", "replica_scan", "birth_death_rates", "moran_rates",
    "Canonical", "GrandCanonical", "IsingRun", "JumpPath", "Langevin", "Microcanonical",
    "NonreciprocalXY", "OnlineMoments", "Trajectory", "XY", "XYResult", "active_particles",
    "autocorrelation", "backends", "bar", "binder_cumulant", "block_sem", "bose_einstein",
    "brownian", "canonical", "committor", "cone_acceptance", "cone_delta_energy", "constrained_glauber", "cone_monte_carlo", "core",
    "crooks_log_ratio", "crossings", "currents", "detailed_balance", "dynamics",
    "edge_characteristic", "entropy_production", "equilibrium", "fast_langevin", "fermi_dirac",
    "fftw", "fluctuator_bath", "fractional_brownian", "fractional_gaussian_noise",
    "generalized", "gillespie", "grand_canonical", "graph_coupling", "green_kubo",
    "heisenberg", "inference", "ising_energy", "ising_scan", "jarzynski", "jump_scgf",
    "kinetic_ising", "kuramoto", "levy_flight", "master_equation", "maxwell_boltzmann", "mbar",
    "mean_first_passage", "microcanonical", "models", "monte_carlo", "mpi_scan", "msd",
    "noise", "noise_spectrum", "nonequilibrium", "ornstein_uhlenbeck", "overdamped",
    "panel_label", "paper_legend", "paper_style", "parallel_tempering", "parameter_scan",
    "phase_factor", "plot_scan", "powerlaw_noise", "random_walk", "rare_events", "rate_matrix",
    "sample_ising", "save_hdf5", "solve_langevin", "solve_system", "spatial_correlation",
    "spin_correlation", "stationary", "step_response", "structure_factor", "style_axes",
    "telegraph_noise", "trajectory_entropy", "underdamped", "vicsek", "visualization",
    "vortex_charge", "wang_landau",
    "gle", "fractional_gle", "prony_gle", "solve_gle", "EnsembleMoments",
    "linear_sde", "linear_transition", "polynomial_sde", "solve_vector",
    "analysis", "processes", "sde", "TimeSeries", "MeanShift", "cross_correlation",
    "first_passage", "time_averaged_msd", "GaussianNoise", "gaussian_noise", "correlated_noise",
    "white_noise", "ou_noise", "shot_noise", "poisson_noise", "brownian_bridge",
    "compound_poisson", "continuous_time_random_walk", "jump_diffusion", "markov_chain",
    "poisson_arrivals", "poisson_process", "renewal_times", "resetting_brownian",
    "telegraph_walk", "solve_sde", "convert_drift",
    "jump", "JumpSummary", "JumpTrajectory", "jump_process", "MCMCRun", "metropolis_hastings",
    "AffineRates", "HawkesPath", "JumpEnsemble", "ProtocolPath", "SemiMarkovPath",
    "gillespie_ensemble", "hawkes", "hawkes_mean", "protocol_gillespie", "semi_markov",
    "tau_leap", "CurrentStatistics", "DrivenProcess", "EntropyBudget", "current_statistics",
    "doob_transform", "entropy_budget", "hatano_sasa", "jump_rate_function",
    "thermodynamic_uncertainty", "tilted_generator", "ProbabilityEstimate",
    "current_tail", "importance_probability",
]
