"""Coupled states, storage limits and pathwise reference checks."""
import unittest

import numpy as np
from scipy import sparse

import statphys as sp


class ManyBody(unittest.TestCase):
    def test_directed_network(self):
        mat = np.array([[0., 2., 0.], [-1., 0., 3.], [1., 0., 0.]])
        force = sp.SpringNetwork(sparse.csr_matrix(mat), pinning=.3)
        x = np.arange(9.).reshape(3, 3)
        expected = mat @ x - (mat.sum(axis=1)[:, None]+.3)*x
        np.testing.assert_allclose(force(0., x), expected)
        for mode in ["overdamped", "underdamped"]:
            args = dict(steps=60, burn_in=7, stride=5, seed=26, dt=.008, mode=mode,
                        store=True, mass=1.3, gamma=.8, temperature=1.2)
            a = sp.coupled_langevin(force, x, chunk_size=3, **args)
            b = sp.coupled_langevin(force, x, backend="numpy", chunk_size=4, **args)
            self.assertEqual(a.backend, "cpu")
            np.testing.assert_allclose(a.final_x, b.final_x, atol=1e-13)
            np.testing.assert_array_equal(a.t, (.008*np.arange(12, 68, 5)))
            if mode == "underdamped":
                np.testing.assert_allclose(a.final_v, b.final_v, atol=1e-13)
            else:
                self.assertIsNone(a.final_v)
            np.testing.assert_array_equal(x, np.arange(9.).reshape(3, 3))
            self.assertAlmostEqual(a.moments["x2"].mean, a.series["x2"].mean())

    def test_ring_chunk_and_clock(self):
        x0 = np.arange(41)/41
        net = sp.SpringNetwork.ring(.7, pinning=.1)
        for mode in ("underdamped", "overdamped"):
            params = dict(dt=.01, seed=2, temperature=.45, gamma=1.2)
            old = getattr(sp, mode)(net, x0, steps=49, **params)
            for force in [net, lambda t, x: net(t, x)]:
                r = sp.coupled_langevin(force, x0, mode=mode, steps=42,
                                        burn_in=7, stride=6, chunk_size=4, **params)
                np.testing.assert_allclose(old.x[-1], r.final_x, atol=1e-13)
                self.assertEqual(r.moments["x2"].count, 7)
                self.assertEqual(r.series, {})
                self.assertIsNone(r.t)
        r = sp.coupled_langevin(lambda t, x: np.full_like(x, t), np.zeros(2),
                                mode="overdamped", dt=.1, steps=4, burn_in=4,
                                temperature=0., stride=2, chunk_size=1)
        np.testing.assert_allclose(r.final_x, .28)

    def test_equipartition(self):
        r = sp.coupled_langevin(sp.SpringNetwork.ring(pinning=1.), np.zeros(4096),
                                dt=.04, steps=600, burn_in=400, stride=20, seed=701)
        self.assertAlmostEqual(r.moments["x2"].mean, 1/np.sqrt(5), delta=.025)
        self.assertAlmostEqual(r.moments["v2"].mean, 1., delta=.04)
        self.assertGreater(np.mean(r.final_x*np.roll(r.final_x, 1)), .10)

    def test_validation(self):
        net = sp.SpringNetwork.ring()
        for extra in (dict(stride=3), dict(chunk_size=0), dict(backend="cuda"),
                      dict(mode="overdamped", v0=0.), dict(observables={"x": lambda t,x,v: x})):
            with self.assertRaises(ValueError):
                sp.coupled_langevin(net, np.zeros(5), steps=4, dt=.1, **extra)
        with self.assertRaises(ValueError):
            sp.coupled_langevin(net, np.zeros((3, 2)), steps=4, dt=.1)
        with self.assertRaises(ValueError):
            sp.coupled_langevin(lambda t,x: 0., np.zeros(4), steps=4, dt=.1)
        with self.assertRaises(TypeError):
            sp.SpringNetwork(np.eye(3))

    def test_strided_memory_paths(self):
        x = np.ones((15, 2))
        def force(t, x):
            return np.roll(x, 1, axis=0)-x+.1*t
        for fn, args in [(sp.underdamped, (force, x)), (sp.overdamped, (force, x)),
                         (sp.ornstein_uhlenbeck, (x,)), (sp.generalized, (force, x)),
                         (sp.solve_langevin, (force, lambda t,x: .1+x*x*.001, x))]:
            kw = {"tau": .4} if fn == sp.generalized else {}
            if fn == sp.solve_langevin:
                kw["interpretation"] = "stratonovich"
            full, thin = (fn(*args, steps=70, dt=.01, stride=s, seed=0, **kw) for s in [1, 7])
            for field in ["t", "x", "v", "bath"]:
                if getattr(full, field) is not None:
                    np.testing.assert_array_equal(getattr(full, field)[::7], getattr(thin, field))

    def test_vector_noise(self):
        def f(x, t):
            return np.roll(x, 1, axis=1)-x
        d = np.arange(1, 8)/7
        for method in ["euler", "heun"]:
            args = dict(steps=8, dt=.01, paths=5, seed=86, method=method, stride=4)
            ref = sp.solve_vector(f, np.diag(d), np.zeros(7), **args)
            for b, diag in [(d, True), (lambda x,t: d, True), (sparse.diags(d), False)]:
                y = sp.solve_vector(f, b, np.zeros(7), diagonal=diag, **args)
                np.testing.assert_allclose(ref.x, y.x, atol=1e-14)
        r = sp.solve_vector(f, .2, np.zeros(100000), diagonal=True, dt=.1, steps=6, stride=6, seed=7)
        self.assertEqual(r.x.shape, (2, 1, 100000))
        with self.assertRaises(ValueError):
            sp.solve_vector(f, np.eye(3), np.zeros(3), diagonal=True, dt=.1, steps=1)

    def test_stream_mcmc(self):
        x = np.zeros((4, 3))
        def density(x):
            return -.5*(np.sum(x*x)+np.sum(np.diff(x, axis=0)**2))
        kw = dict(samples=300, burn_in=40, stride=3, scale=.4, seed=23)
        full = sp.metropolis_hastings(density, x, **kw)
        r = sp.metropolis_hastings(density, x, **kw, store=False,
                                   observables={"norm": lambda x: np.mean(x*x)})
        self.assertIsNone(r.samples)
        self.assertIsNone(r.log_density)
        np.testing.assert_array_equal(full.samples[-1], r.final_state)
        self.assertEqual(r.acceptance, full.acceptance)
        self.assertAlmostEqual(r.moments["norm"].mean, np.mean(full.samples**2))

    def test_sparse_channels(self):
        changes = np.array([[1, 0, 2], [0, 2, 0]])
        kw = dict(dt=.01, steps=40, stride=4, paths=8, seed=12)
        ref = sp.tau_leap([1, 2, 0], changes, [2, 3], **kw)
        for cls in (sparse.csr_matrix, sparse.csc_matrix):
            r = sp.tau_leap([1, 2, 0], cls(changes), [2, 3], **kw)
            np.testing.assert_array_equal(ref.x, r.x)
        with self.assertRaises(ValueError):
            sp.tau_leap([1, 2, 0], sparse.csr_matrix(changes.astype(float)), [2, 3], **kw)


    def test_exact_sparse_clock_and_residence(self):
        delta = np.array([[-1, 1, 0], [0, -1, 1], [1, 0, -1]])
        def run(changes, store):
            return sp.jump_process([12, 1, 0], changes, lambda x: .2*x, 17.,
                                   seed=98, store=store)
        ref = run(delta, True)
        for mat in (delta, sparse.csr_matrix(delta), sparse.csc_matrix(delta)):
            full, summary = run(mat, True), run(mat, False)
            np.testing.assert_array_equal(full.t, ref.t)
            np.testing.assert_array_equal(full.x, ref.x)
            np.testing.assert_array_equal(summary.final_state, ref.x[-1])
            np.testing.assert_allclose(summary.time_average(), ref.time_average(), atol=1e-13)
            self.assertEqual(summary.events, len(ref.channels))
            self.assertAlmostEqual(summary.mean.sum(), 13)
        frozen = sp.jump_process([2, 3], sparse.csr_matrix([[0, 0]]),
                                 lambda x: [0.], 1., store=False)
        np.testing.assert_array_equal(frozen.mean, [2., 3.])
        with self.assertRaises(OverflowError):
            sp.jump_process([2**63-1], sparse.csr_matrix([[1]]),
                            lambda x: [100.], 2., store=False, seed=3)

    def test_vector_milstein(self):
        x = np.arange(1., 7.)
        z = np.random.default_rng(1).standard_normal((60, 2, 6))
        kw = dict(dt=.01, steps=60, method="milstein", stride=5)
        scalar = sp.solve_sde(lambda x,t: -.2*x, lambda x,t: .3*x, np.tile(x, 2),
                              diffusion_dx=.3, paths=12, noise=z.reshape(60, 12), **kw)
        vector = sp.solve_vector(lambda x,t: -.2*x, lambda x,t: .3*x, x, diagonal=True,
                                 diffusion_dx=.3, paths=2, noise=z, **kw)
        np.testing.assert_allclose(vector.x.reshape(-1, 12), scalar.x, atol=1e-14)
        for extras in ({}, {"diagonal": True}, {"diagonal": True, "diffusion_dx": .3,
                                                 "driver_cov": np.eye(6)}):
            with self.assertRaises(ValueError):
                sp.solve_vector(x, x, x, **extras, **kw)

    def test_system_thinning(self):
        x = np.arange(1., 7.)
        def f(t, x):
            return t + np.roll(x, 1) - x
        for method in ("euler", "heun", "srk"):
            g = np.eye(6) if method != "srk" else x[:, None]
            kw = dict(dt=.01, steps=60, method=method, seed=6)
            ref = sp.solve_system(f, lambda t,x: g, x, **kw)
            thin = sp.solve_system(f, lambda t,x: g, x, stride=6, **kw)
            np.testing.assert_array_equal(ref.x[::6], thin.x)
            if method != "srk":
                for b, diag in ((sparse.csr_matrix(g), False), (1., True)):
                    other = sp.solve_system(f, b, x, **kw, stride=6, diagonal=diag)
                    np.testing.assert_allclose(other.x, thin.x, atol=1e-14)
