"""Memory friction, fluctuation-dissipation and fractional quadrature."""
import unittest

import numpy as np
from scipy.special import gamma as gamma_function

import statphys as sp


class Prony(unittest.TestCase):
    def test_equilibrium(self):
        paths = 16000
        rng = np.random.default_rng(5)
        g, tau = np.array([.7, 1.1]), np.array([.3, 1.4])
        mass, k, kt = 2., 1.5, 1.2
        kw = dict(gamma=g, tau=tau, stiffness=k, mass=mass, temperature=kt,
                  paths=paths, dt=.4, steps=4, workers=4, seed=19)
        r = sp.prony_gle(rng.normal(scale=np.sqrt(kt/k), size=paths),
                         rng.normal(scale=np.sqrt(kt/mass), size=paths), store=False, **kw)
        variance = np.r_[kt/k, kt/mass, kt*g/tau]
        scaled = r.covariance/np.sqrt(np.outer(variance, variance))
        np.testing.assert_allclose(scaled, np.broadcast_to(np.eye(4), scaled.shape), atol=.045)
        np.testing.assert_allclose(r.mean, 0., atol=.045)

    def test_mode_order_and_storage(self):
        kw = dict(dt=.2, steps=4, gamma=[.1,.4], tau=[.05,.3], seed=9, paths=301,
                  bath0=[.1,-.2], bias=.2)
        r = sp.gle.prony(.3, .2, **kw)
        s = sp.gle.prony(.3, .2, **kw, workers=3, store=False)
        x = np.concatenate((r.x[..., None], r.v[..., None], r.bath), axis=-1)
        np.testing.assert_allclose(s.mean, x.mean(axis=1), atol=1e-14)
        np.testing.assert_allclose(x[0, 0], [.3, .2, .1, -.2])
        np.testing.assert_allclose(sp.gle.prony_kernel([0., .5], gamma=.5, tau=.25),
                                   [2., 2*np.exp(-2.)])

    def test_midpoint_converges_to_embedding(self):
        modes = dict(gamma=[.8, .3], tau=[.5, .9])
        errors = []
        for steps in (10, 20, 40, 80):
            args = dict(dt=2./steps, steps=steps, temperature=0., mass=1.2)
            ref = sp.gle.prony(1., .7, stiffness=.4, **modes, **args)
            x = sp.gle.solve(lambda x,t: -.4*x, 1., .7,
                             kernel=lambda lag: sp.gle.prony_kernel(lag, **modes), **args)
            errors.append(np.hypot(x.x[-1]-ref.x[-1], x.v[-1]-ref.v[-1]))
        np.testing.assert_allclose(np.array(errors[:-1])/errors[1:], 4., rtol=.025)

    def test_invalid_modes(self):
        for g, tau in (([], []), ([1.], [1., 2.]), (1., 0.), (-1., 1.)):
            with self.assertRaises(ValueError):
                sp.gle.prony(0., gamma=g, tau=tau, dt=.1, steps=1)


class Memory(unittest.TestCase):
    def test_causal_fft(self):
        for n in (65, 128, 513, 1001):
            args = dict(dt=.02, steps=n, paths=4, kernel=lambda t: .6*np.exp(-t)*np.cos(2*t),
                        random_force=np.random.default_rng(n).normal(size=(n, 4)))
            def force(x, t):
                return -.1*x**3+np.cos(t)

            a = sp.solve_gle(force, .7, .6, method="direct", **args)
            b = sp.solve_gle(force, .7, .6, method="fft", **args)
            np.testing.assert_allclose(a.x, b.x, atol=1e-12)
            np.testing.assert_allclose(a.v, b.v, atol=1e-12)
            args["random_force"][n//2:] += 1.
            c = sp.solve_gle(force, .7, .6, method="fft", **args)
            np.testing.assert_array_equal(b.x[:n//2+1], c.x[:n//2+1])

    def test_velocity_fdt_exact_discrete(self):
        # Propagate a factor of the joint covariance as deterministic paths.
        # Each column represents one independent unit normal variable.
        from scipy.linalg import toeplitz

        n, h, kt, mass = 96, .07, 1.7, 1.4
        k = sp.gle.fractional_kernel(n, dt=h, alpha=.72)
        eta = np.zeros((n, n+1))
        eta[:, 1:] = np.linalg.cholesky(kt*toeplitz(k))
        v = np.zeros(n+1)
        v[0] = np.sqrt(kt/mass)
        r = sp.gle.solve(0., 0., v, kernel=k, dt=h, steps=n, paths=n+1, mass=mass,
                         random_force=eta, method="fft")
        cov = r.v @ r.v.T
        np.testing.assert_allclose(cov.diagonal(), kt/mass, atol=1e-13)
        np.testing.assert_allclose(cov, toeplitz(cov[0]), atol=1e-13)

    def test_free_particle_and_stride(self):
        args = dict(kernel=np.zeros(60), dt=.04, mass=2., steps=60, paths=4)
        r = sp.gle.solve(3., 1., 2., stride=5, **args)
        np.testing.assert_allclose(r.x[:, 0], 1.+2.*r.t+.75*r.t**2)
        np.testing.assert_allclose(r.v[:, 0], 2.+1.5*r.t)

    def test_fractional_kernel(self):
        for a in (.05, .5, .95):
            h = .02
            k = sp.gle.fractional_kernel(1024, dt=h, alpha=a, gamma=1.3)
            j = np.arange(20)
            ref = (abs(j+1)**(2-a)-2*j**(2-a)+abs(j-1)**(2-a))
            np.testing.assert_allclose(k[:20], 1.3*h**(-a)*ref/gamma_function(3-a), rtol=1e-10)
            self.assertTrue(np.all(k > 0))
            self.assertAlmostEqual(k[-1]*gamma_function(1-a)*(1023*h)**a/1.3, 1., delta=1.e-6)

    def test_fractional_thermal_drive(self):
        p, n = 16000, 20
        kw = dict(dt=.1, steps=n, paths=p, seed=11, alpha=.61, mass=2., temperature=3.)
        v = np.random.default_rng(18).normal(scale=np.sqrt(1.5), size=p)
        a = sp.fractional_gle(0., 0., v, **kw)
        b = sp.fractional_gle(0., 0., v, stride=4, **kw)
        np.testing.assert_array_equal(a.v[::4], b.v)
        np.testing.assert_allclose(a.v.var(1), 1.5, atol=.06)

    def test_invalid(self):
        args = dict(dt=.1, steps=3, kernel=np.ones(3))
        for bad in (dict(kernel=[1.]), dict(kernel=[1., 2., 3.]), dict(method="implicit"),
                    dict(random_force=np.zeros(3)), dict(mass=0.), dict(stride=2),
                    dict(seed=1, random_force=np.ones((3, 1)))):
            with self.assertRaises(ValueError):
                sp.gle.solve(0., 0., **{**args, **bad})
        for a in (0., 1., 1.1, np.nan):
            with self.assertRaises(ValueError):
                sp.gle.fractional_kernel(3, dt=.1, alpha=a)

    def test_fractional_velocity_relaxation(self):
        from scipy.special import rgamma

        # At unit mass and friction, v(t)=E_{3/2}(-t**(3/2)) for alpha=1/2.
        errors = []
        for n in (32, 64, 128, 256):
            r = sp.gle.fractional(0., 0., 1., dt=4/n, steps=n, temperature=0., alpha=.5)
            exact = np.polynomial.polynomial.polyval(-r.t**1.5, rgamma(1+np.arange(60)*1.5))
            errors.append(np.max(abs(r.v[:, 0]-exact)))
        self.assertLess(errors[-1], 2.1e-5)
        self.assertGreater(min(np.array(errors[:-1])/errors[1:]), 3.8)
