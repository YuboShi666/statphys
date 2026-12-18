"""Analysis of single trajectories and ensembles of independent simulations."""
from ..ising import block_sem, sample_ising
from ..visualization import plot_scan
from .scans import ReplicaSummary, ising_scan, parameter_scan, replica_scan
from .series import (
    MeanShift,
    TimeSeries,
    autocorrelation,
    binder_cumulant,
    cross_correlation,
    crossings,
    first_passage,
    noise_spectrum,
    spatial_correlation,
    spin_correlation,
    structure_factor,
    time_averaged_msd,
)
from .series import _series as _series

__all__ = [
    "MeanShift", "ReplicaSummary", "TimeSeries", "autocorrelation", "binder_cumulant",
    "block_sem", "cross_correlation", "crossings", "first_passage", "ising_scan",
    "noise_spectrum", "parameter_scan", "plot_scan", "replica_scan", "sample_ising",
    "spatial_correlation", "spin_correlation", "structure_factor", "time_averaged_msd",
]
