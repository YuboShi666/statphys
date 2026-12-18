"""Explicit backend selection. Optional runtimes are loaded on first use."""
from . import cpp, cuda, numpy
from .optional import fftw, graph_coupling, mpi_scan, save_hdf5

__all__ = ["array_module", "cpp", "cuda", "numpy", "fftw", "graph_coupling", "mpi_scan", "save_hdf5"]


def array_module(backend):
    """Return the array implementation for cpu, numpy or cuda."""
    if backend in ("cpu", "numpy"):
        return numpy.array_module()
    if backend == "cuda":
        return cuda.array_module()
    raise ValueError("backend must be 'cpu', 'numpy' or 'cuda'")
