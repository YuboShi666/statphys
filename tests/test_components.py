"""Compatibility, physical invariants and explicit-increment integration."""
import unittest

import numpy as np
from scipy import sparse

import statphys as sp


class Components(unittest.TestCase):
    def test_legacy_paths(self):
        from statphys.analysis import parameter_scan
        from statphys.core import OnlineMoments, native_seed
        from statphys.coupled import CoupledResult, SpringNetwork, coupled_langevin
        from statphys.langevin import Trajectory
        from statphys.models.xy import vortex_charge
        from statphys.plotting import paper_style

        self.assertIs(OnlineMoments, sp.observables.OnlineMoments)
        self.assertIs(native_seed, sp.random.native_seed)
        self.assertIs(CoupledResult, sp.dynamics.CoupledResult)
        self.assertIs(SpringNetwork, sp.interactions.SpringNetwork)
        self.assertIs(coupled_langevin, sp.dynamics.coupled_langevin)
        self.assertIs(Trajectory, sp.core.Trajectory)
        self.assertIs(vortex_charge, sp.observables.vortex_charge)
        self.assertIs(paper_style, sp.visualization.paper_style)
        self.assertIs(parameter_scan, sp.parameter_scan)
        self.assertIs(sp.backends.array_module("numpy"), np)
        self.assertIs(sp.backends.array_module("cpu"), np)

    def test_seed_order(self):
        reference = np.random.SeedSequence(17).spawn(6)
        expected = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in reference]
        seeds = sp.random.spawn_seeds(6, seed=17)
        self.assertEqual(list(seeds), expected)
        draws = [g.normal() for g in sp.random.streams(6, seed=17)]
        for workers in (1, 3):
            result = sp.parameter_scan(lambda _, seed: np.random.default_rng(seed).normal(),
                                       range(6), seed=17, workers=workers)
            self.assertEqual(result, draws)
        self.assertEqual(len(set(draws)), 6)

    def test_wiener_units_and_partition(self):
        w = sp.noise.Wiener(seed=7)
        first = w.increment(.04, (3, 50000))
        other = sp.noise.Wiener(seed=7)
        np.testing.assert_array_equal(first, [other.increment(.04, 50000) for _ in range(3)])
        self.assertAlmostEqual(first.var(), .04, delta=.0006)
        with self.assertRaises(ValueError):
            w.increment(0.)

    def test_boundaries(self):
        x = np.array([-9., -4., -1., 0., 1., 2., 3., 4., 7., 9.])
        np.testing.assert_array_equal(sp.boundary.reflect(x, 0, 2),
                                      [1, 0, 1, 0, 1, 2, 1, 0, 1, 1])
        np.testing.assert_array_equal(sp.boundary.periodic(x, 0, 2), x % 2)
        np.testing.assert_array_equal(
            sp.boundary.reflect([[6., 18.], [-4., -6.]], [-1, 0], [1, 5]),
            [[0., 2.], [0., 4.]],
        )
        for fn in (sp.boundary.periodic, sp.boundary.reflect):
            with self.assertRaises(ValueError):
                fn(x, 2, 2)
            with self.assertRaises(ValueError):
                fn(x, [0., 0.], 1.)
            with self.assertRaises(ValueError):
                fn([np.inf], 0., 1.)

    def test_ring_orientation_and_modes(self):
        theta = np.linspace(0., 2*np.pi, 32, endpoint=False)
        modes = np.stack((theta, -theta))
        torque = sp.interactions.phase_ring(modes, left=.5, right=1.5)
        np.testing.assert_allclose(torque[0], np.sin(theta[1]), atol=1e-14)
        np.testing.assert_allclose(torque[1], -torque[0], atol=1e-14)
        np.testing.assert_allclose(sp.observables.phase_order(modes, axis=1), 0., atol=1e-14)
        self.assertAlmostEqual(sp.observables.phase_order(np.full(20, 1.2)), 1.)
        mode = np.sin(theta)
        np.testing.assert_allclose(sp.operators.periodic_laplacian(mode, spacing=.5),
                                   -16*np.sin(np.pi/32)**2 * mode, atol=1e-14)
        spring = sp.SpringNetwork.ring(coupling=3.)
        np.testing.assert_allclose(spring(0., mode), 3 * sp.operators.periodic_laplacian(mode))
        self.assertAlmostEqual(spring(1., mode).sum(), 0.)

    def test_measurements_are_atomic(self):
        stats = sp.observables.OnlineObservables({
            "mean": lambda t, x: x.mean(),
            "bad": lambda t, x: x,
        })
        with self.assertRaises(ValueError):
            stats.update(0., np.ones(10))
        self.assertEqual(stats.moments["mean"].count, 0)


class Integration(unittest.TestCase):
    def test_step_and_run_match_vector_solver(self):
        x0 = np.array([.15, -.25, .37])
        z = np.random.default_rng(42).normal(size=(40, 3))
        dt = .005
        dw = z * np.sqrt(dt)

        def f(t, x):
            self.assertFalse(x.flags.writeable)
            return np.roll(x, 1, axis=-1) - 2*x + t

        def g(t, x):
            return .3 + .2*x + t**2

        for name, cls in [("euler", sp.integrators.EulerMaruyama),
                          ("heun", sp.integrators.Heun), ("milstein", sp.integrators.Milstein)]:
            method = cls()
            derivative = .2 if name == "milstein" else None
            old = sp.solve_vector(lambda x, t: f(t, x), lambda x, t: g(t, x), x0,
                                  dt=dt, steps=40, method=name, noise=z[:, None, :],
                                  diagonal=True, diffusion_dx=derivative)
            result = method.run(f, g, x0, dt=dt, steps=40, increments=dw,
                                store=True, diffusion_dx=derivative)
            state = x0.copy()
            for i, draw in enumerate(dw):
                state = method.step(state, drift=f, diffusion=g, dt=dt, dW=draw, t=i*dt,
                                    diffusion_dx=derivative)
                np.testing.assert_allclose(state, result.x[i+1], atol=1e-14, rtol=0.)
            np.testing.assert_allclose(result.x, old.x[:, 0], atol=1e-14, rtol=0.)
            np.testing.assert_array_equal(result.t, old.t)
            np.testing.assert_array_equal(x0, result.x[0])
            self.assertTrue(x0.flags.writeable)

    def test_milstein_and_heun_one_noise_draw(self):
        def g(t, x):
            return x
        kw = dict(x=2., drift=0., diffusion=g, dW=.3, dt=.04)
        self.assertAlmostEqual(sp.integrators.Heun().step(**kw), 2*(1 + .3 + .5*.3**2))
        self.assertAlmostEqual(sp.integrators.Milstein().step(**kw, diffusion_dx=1.),
                               2*(1 + .3 + .5*(.3**2 - .04)))

    def test_shared_drivers(self):
        factor = np.array([[1., 0.], [.2, .5], [0., -1.]])
        dw = np.array([[.1, .05], [.2, -.15]])
        for g in (factor, sparse.csr_matrix(factor)):
            result = sp.solve(0., g, np.zeros(3), diagonal=False, dt=.01, steps=2,
                              method="heun", increments=dw)
            np.testing.assert_allclose(result.final_x, factor @ dw.sum(axis=0))

    def test_large_state_and_streaming(self):
        w = sp.noise.Wiener(11)
        x0 = np.zeros((1000, 100))
        r = sp.solve(lambda t, x: -x, .5, x0, steps=8, dt=.02, increments=w, stride=2,
                     observables={"x2": lambda t, x: np.mean(x*x)})
        self.assertIsNone(r.x)
        self.assertIsNone(r.t)
        self.assertEqual(r.moments["x2"].count, 4)
        other = sp.solve(lambda t, x: -x, .5, x0, steps=8, dt=.02, seed=11,
                         store=True, stride=2)
        np.testing.assert_array_equal(r.final_x, other.x[-1])
        self.assertAlmostEqual(r.moments["x2"].mean, np.mean(other.x[1:]**2))
        expected = .5**2*.02 * sum(.98**(2*i) for i in range(8))
        self.assertAlmostEqual(np.mean(r.final_x**2), expected, delta=.001)

    def test_after_each_step_before_sampling(self):
        calls = []

        def record(t, x):
            calls.append(t)
            return x + 1.

        update = sp.operators.compose(record, lambda t, x: sp.boundary.reflect(x, 0., 2.))
        r = sp.solve(0., 0., [0.], steps=4, dt=.25, after_step=update,
                     observables={"mean": lambda t, x: x.mean()}, stride=2, store=True)
        self.assertEqual(calls, [.25, .5, .75, 1.])
        np.testing.assert_array_equal(r.x[:, 0], [0., 2., 2.])
        self.assertEqual(r.moments["mean"].mean, 2.)

    def test_invalid_inputs(self):
        for option in (dict(method="unknown"), dict(method="milstein"), dict(diffusion_dx=2.),
                       dict(seed=1, increments=np.zeros((2, 3))), dict(increments=np.zeros(2)),
                       dict(after_step=lambda t, x: x[:1]), dict(stride=3),
                       dict(observables={"nonscalar": lambda t, x: x})):
            with self.assertRaises(ValueError):
                sp.solve(0., 1., np.zeros(3), dt=.1, steps=2, **option)
        with self.assertRaises(ValueError):
            sp.integrators.EulerMaruyama().step([0., 0.], drift=0., diffusion=1., dt=.1, dW=.2)
        with self.assertRaises(ValueError):
            sp.solve(0., np.eye(3), np.ones(3), dt=.1, steps=3)

    def test_shared_path_strong_order(self):
        # Group fine increments so all resolutions follow the same Brownian path.
        npaths = 4096
        increments = np.random.default_rng(2026).normal(size=(256, npaths)) / 16
        exact = np.exp(.1 - .5*.4**2 + .4*increments.sum(axis=0))
        for method, order in (("euler", .5), ("heun", 1.), ("milstein", 1.)):
            # Convert the Itô drift to Stratonovich for the Heun calculation.
            rate = .1 - .5*.4**2 if method == "heun" else .1
            errors = []
            for steps in (32, 64, 128, 256):
                result = sp.solve(
                    lambda t, x: rate*x, lambda t, x: .4*x, np.ones(npaths),
                    dt=1/steps, steps=steps, method=method,
                    increments=increments.reshape(steps, -1, npaths).sum(axis=1),
                    diffusion_dx=.4 if method == "milstein" else None,
                )
                errors.append(np.sqrt(np.mean((result.final_x - exact)**2)))
            self.assertTrue(np.all(np.diff(errors) < 0))
            self.assertAlmostEqual(np.log2(errors[0]/errors[-1])/3, order, delta=.12)

    def test_user_stepper(self):
        class ExactRelaxation:
            def step(self, x, *, t, dt, dW, drift, diffusion, diagonal, diffusion_dx):
                return x * np.exp(-dt) + diffusion * dW

        result = sp.solve(0., 0., [1., -2.], method=ExactRelaxation(), dt=.1, steps=10)
        np.testing.assert_allclose(result.final_x, np.array([1., -2.]) / np.e)
