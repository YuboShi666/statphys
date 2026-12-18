"""Optional adapters. Dependencies load only when selected."""
from ..random import spawn_seeds


def fftw():
    """Return a context manager for SciPy FFT calls using pyFFTW."""
    from pyfftw.interfaces import scipy_fft
    from scipy.fft import set_backend

    return set_backend(scipy_fft, only=True)


def graph_coupling(graph, *, nodes=None, weight="weight"):
    """CSR coupling matrix. An edge from j to i acts on i, hence J[i,j]."""
    import networkx as nx

    order = list(graph) if nodes is None else list(nodes)
    return nx.to_scipy_sparse_array(graph, nodelist=order, weight=weight,
                                     dtype=float).T.tocsr()


def save_hdf5(path, result):
    """Write XY data to a new file without replacing existing runs."""
    import h5py

    with h5py.File(path, "x") as f:
        f.attrs["backend"] = result.backend
        f.create_dataset("final_angles", data=result.final_angles, compression="gzip")
        if result.t is not None:
            f.create_dataset("time", data=result.t)
        for name, moment in result.moments.items():
            group = f.create_group(name)
            group.attrs.update(count=moment.count, mean=moment.mean, m2=moment.m2)
            if name in result.series:
                group.create_dataset("series", data=result.series[name], compression="gzip")


def mpi_scan(function, values, *, seed, comm=None):
    """Collective parameter scan. Each rank supplies the same grid and integer seed."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD if comm is None else comm
    grid = list(values)
    if not grid or seed is None:
        raise ValueError("supply a nonempty grid and a common seed")
    seeds = spawn_seeds(len(grid), seed=seed)
    local = []
    for i in range(comm.rank, len(grid), comm.size):
        try:
            local.append((i, function(grid[i], seed=seeds[i]), None))
        except Exception as error:
            local.append((i, None, repr(error)))
            break
    parts = comm.allgather(local)
    result = [None]*len(grid)
    for part in parts:
        for i, value, error in part:
            if error:
                raise RuntimeError(f"scan failed at grid point {i} with {error}")
            result[i] = value
    return result
