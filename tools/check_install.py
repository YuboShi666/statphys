"""Exercise an installed wheel outside the source tree."""
from importlib.metadata import version

import numpy as np
import statphys as sp

path = sp.gillespie([[0, 2], [1, 0]], initial=0, t_end=1000, seed=1)
np.testing.assert_allclose(path.occupation().sum(), 1.0)
absorbing = sp.gillespie([[0, 0], [1, 0]], initial=0, t_end=10, seed=1)
np.testing.assert_array_equal(absorbing.occupation(), [1.0, 0.0])
print("StatPhys", version("statphys"), path.occupation())

assert sp.__version__ == version("statphys")
network = sp.SpringNetwork.ring(pinning=1.)
x0 = np.linspace(-1, 1, 256)
kw = dict(dt=.02, steps=64, stride=16, seed=8)
native = sp.coupled_langevin(network, x0, backend="cpu", **kw)
baseline = sp.coupled_langevin(network, x0, backend="numpy", **kw)
np.testing.assert_allclose(native.final_x, baseline.final_x, atol=1e-12)

# Check a batched product without using BLAS to compute the reference.
# Some virtual ARM CPUs can trigger an incompatible OpenBLAS kernel.
z = np.random.default_rng(12).standard_normal((30, 17, 3))
root = np.array([[1., .2, 0.], [.2, 2., 0.], [0., 0., .3]])
np.testing.assert_allclose(
    z @ root.T, np.einsum("ijk,lk->ijl", z, root, optimize=False),
    rtol=1e-13, atol=1e-13,
    err_msg="NumPy matrix multiplication failed. Check the BLAS backend before simulating.",
)
