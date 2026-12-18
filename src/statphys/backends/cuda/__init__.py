"""Optional CuPy device selection for the array-based XY solver."""


def array_module():
    """Load CuPy only on request and require a visible CUDA device."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return cp
    except (ImportError, RuntimeError, OSError) as exc:
        raise RuntimeError("cuda requires CuPy and a working CUDA device") from exc
    raise RuntimeError("no CUDA device available")
