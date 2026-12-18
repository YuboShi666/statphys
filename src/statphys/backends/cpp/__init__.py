"""Lazy access to the compiled CPU kernels."""
from functools import lru_cache


@lru_cache(maxsize=1)
def kernels():
    """Resolve the compiled extension on first use without selecting a fallback."""
    from ... import _native

    return _native
