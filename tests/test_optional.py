"""Run with extras installed to check optional dependency boundaries."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import statphys as sp


def requires(name):
    return unittest.skipUnless(importlib.util.find_spec(name), f"install {name} to run")


class Optional(unittest.TestCase):
    @requires("networkx")
    def test_graph(self):
        import networkx as nx

        graph = nx.DiGraph()
        graph.add_edge(2, 1, weight=4)
        m = sp.graph_coupling(graph, nodes=[1,2])
        np.testing.assert_array_equal(m.toarray(), [[0,4],[0,0]])

    @requires("h5py")
    def test_hdf5(self):
        import h5py

        with tempfile.TemporaryDirectory() as d:
            result = sp.Langevin(sp.XY((4,5)), dt=.1, temperature=.1).run(5, seed=42)
            p = Path(d)/"run.h5"
            sp.save_hdf5(p, result)
            with h5py.File(p) as f:
                np.testing.assert_array_equal(f["final_angles"][:], result.final_angles)
                self.assertEqual(f["magnetization"].attrs["count"], 5)
            with self.assertRaises(FileExistsError):
                sp.save_hdf5(p, result)

    @requires("pyfftw")
    def test_fftw(self):
        x = sp.powerlaw_noise(120, seed=42, dt=.01)
        with sp.fftw():
            np.testing.assert_allclose(x, sp.powerlaw_noise(120, seed=42, dt=.01), atol=1e-12)

    @requires("emcee")
    def test_inference(self):
        initial = np.random.default_rng(8).normal(size=(8,2))

        def chain():
            return sp.inference.ensemble_sample(lambda x: -.5*x@x, initial,
                                                steps=10, seed=42).get_chain()

        np.testing.assert_equal(chain(), chain())

    @requires("pymbar")
    def test_mbar(self):
        m = sp.mbar([[0.]*4, [1.]*4], [2,2])
        self.assertAlmostEqual(m.f_k[1]-m.f_k[0], 1.)
        df, err = sp.bar([1,2,1,3], [-.9,-.1,-2,-1], 1.)
        self.assertAlmostEqual(df, 1.3529696769)
        self.assertGreater(err, 0.)

    @requires("mpi4py")
    def test_distributed_scan(self):
        def sample(x, seed):
            return np.random.default_rng(seed).normal(x)

        self.assertEqual(sp.mpi_scan(sample, range(6), seed=6),
                         sp.parameter_scan(sample, range(6), workers=2, seed=6))

    @requires("matplotlib")
    def test_xy_plot(self):
        import matplotlib.pyplot as plt

        r = sp.Langevin(sp.XY((8,8)), temperature=.5, dt=.01).run(
            20, observables=("magnetization", "correlation", "entropy_production",
                             "vortex_density", "directed_energy"), seed=32)
        fig = r.plot()
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 5)
        plt.close(fig)
        ax = sp.visualization.plot_texture(r.final_angles)
        ax.figure.canvas.draw()
        plt.close(ax.figure)

    @requires("cupy")
    def test_cuda(self):
        try:
            sp.backends.array_module("cuda")
        except RuntimeError:
            self.skipTest("CUDA hardware unavailable")
        model = sp.NonreciprocalXY((8,8), alpha=1.)
        z = np.random.default_rng(3).normal(size=(50,8,8))
        def run(backend):
            return sp.Langevin(model, temperature=.2, dt=.01, backend=backend).run(
                50, stride=10, initial="ordered", noise=z)
        cpu, gpu = run("cpu"), run("cuda")
        np.testing.assert_allclose(cpu.final_angles, gpu.final_angles, atol=1.e-10)
