import unittest

import numpy as np

from statphys import (fast_langevin, generalized, ornstein_uhlenbeck,
                      overdamped, solve_langevin, underdamped)


class Dynamics(unittest.TestCase):
    def test_zero_temperature(self):
        def force(t, x):
            return .2 - x - .5*x**3

        for fn in (overdamped, underdamped, generalized):
            args = dict(dt=.03, steps=100, temperature=0., gamma=.7)
            if fn != overdamped:
                args.update(v0=.2, mass=1.7)
            if fn == generalized:
                args.update(tau=.3, bath0=-.6)
            a = fn(force, [.3, .8], **args)
            b = fast_langevin(fn.__name__, [.3, .8], bias=.2, linear=-1, cubic=-.5, **args)
            for key in ("x", "v", "bath"):
                if getattr(a, key) is not None:
                    np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-13)

    def test_parallel_stride(self):
        for model in ("overdamped", "underdamped", "generalized", "ou", "ito", "stratonovich"):
            args = dict(dt=.02, steps=60, seed=7)
            if model == "generalized":
                args["tau"] = .4
            a = fast_langevin(model, np.ones((4, 3)), **args)
            b = fast_langevin(model, np.ones((4, 3)), stride=10, workers=3, **args)
            np.testing.assert_allclose(a.t[::10], b.t)
            for key in ("x", "v", "bath"):
                if getattr(a, key) is not None:
                    np.testing.assert_array_equal(getattr(a, key)[::10], getattr(b, key))

    def test_diffusion(self):
        args = dict(dt=.02, steps=50, temperature=3., gamma=2., seed=12)
        x = np.zeros(12000)
        for run in (overdamped(lambda t, x: 0., x, **args),
                    fast_langevin("overdamped", x, **args)):
            self.assertAlmostEqual(run.x[-1].var(), 3., delta=.15)

    def test_ou(self):
        args = dict(dt=.5, steps=1, rate=2., diffusion=3., mean=1., seed=3)
        x = np.zeros(20000)
        for run in (ornstein_uhlenbeck(x, **args), fast_langevin("ou", x, **args)):
            self.assertAlmostEqual(run.x[-1].mean(), 1-np.exp(-1), delta=.04)
            self.assertAlmostEqual(run.x[-1].var(), 1.5*(1-np.exp(-2)), delta=.06)

    def test_geometric_noise(self):
        args = dict(dt=.01, steps=100, seed=13)
        x = np.ones(10000)
        for mode, expected in [("ito", 1.), ("stratonovich", np.exp(.125))]:
            a = solve_langevin(lambda t, x: 0., lambda t, x: .5*x, x,
                               interpretation=mode, **args)
            b = fast_langevin(mode, x, volatility=.5, **args)
            for run in (a, b):
                self.assertAlmostEqual(run.x[-1].mean(), expected, delta=.025)

    def test_equilibrium(self):
        for model, opts in [("underdamped", {}), ("generalized", {"tau": .5})]:
            result = fast_langevin(model, np.zeros(5000), linear=-2., mass=2.,
                                   gamma=2., temperature=3., dt=.05, steps=400,
                                   stride=400, workers=2, seed=42, **opts)
            self.assertAlmostEqual(result.x[-1].var(), 1.5, delta=.11)
            self.assertAlmostEqual(result.v[-1].var(), 1.5, delta=.11)
            if result.bath is not None:
                self.assertAlmostEqual(result.bath[-1].var(), 12., delta=.85)

    def test_validation(self):
        for opts in [dict(dt=0), dict(stride=3), dict(workers=0), dict(mass=-1)]:
            with self.assertRaises(ValueError):
                fast_langevin("underdamped", 1., **dict(dict(dt=.1, steps=10), **opts))
        with self.assertRaises(TypeError):
            fast_langevin("ou", 1., dt=.1, steps=1, gamma=1.)
        with self.assertRaises(ValueError):
            generalized(lambda t, x: 0., 0., dt=.1, steps=1, tau=-1.)

    def test_adjacent_seeds(self):
        def run(seed):
            return fast_langevin("ou", np.zeros(4), dt=.1, steps=5, seed=seed).x
        self.assertFalse(np.array_equal(run(1)[:, 1:], run(2)[:, :-1]))
