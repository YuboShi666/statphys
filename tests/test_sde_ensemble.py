"""Exact transition laws, coupled paths and reproducible thread scheduling."""
import unittest

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm

import statphys as sp


class Linear(unittest.TestCase):
    def test_van_loan_against_quadrature(self):
        a = np.array([[-1., 3.], [-.2, -.4]])
        b = np.array([[1., 2., .2], [0., .7, -.3]])
        c = np.array([-.3, .9])
        r = np.array([[1., .5, 0.], [.5, .8, .1], [0., .1, .7]])
        f, u, q = sp.linear_transition(a, b, dt=3., bias=c, driver_cov=r)
        shift, _ = quad_vec(lambda t: expm(t*a) @ c, 0, 3.)
        cov, _ = quad_vec(lambda t: expm(t*a) @ b @ r @ b.T @ expm(t*a.T), 0, 3.)
        np.testing.assert_allclose(f, expm(3*a), atol=1e-13)
        np.testing.assert_allclose(u, shift, atol=1e-13)
        np.testing.assert_allclose(q, cov, atol=1e-13)

    def test_integrated_brownian(self):
        h = .7
        f, u, q = sp.linear_transition([[0., 1.], [0., 0.]], [[0.], [2.]],
                                       bias=[0., 3.], dt=h)
        np.testing.assert_allclose(f, [[1, h], [0, 1]])
        np.testing.assert_allclose(u, [1.5*h*h, 3*h])
        np.testing.assert_allclose(q, 4*np.array([[h**3/3, h*h/2], [h*h/2, h]]))

    def test_stiff_ou(self):
        f, u, q = sp.sde.linear_transition([[-2000]], [[2]], dt=1., bias=[4000])
        np.testing.assert_allclose([f.item(), u.item(), q.item()], [0., 2., .001], atol=1e-13)

    def test_law_with_degenerate_noise(self):
        x = sp.linear_sde(np.zeros((2, 2)), np.eye(2), [0., 0.], driver_cov=[[1, -1], [-1, 1]],
                          dt=.2, steps=5, paths=8000, workers=3, seed=13).x
        np.testing.assert_allclose(x.sum(-1), 0., atol=1e-13)
        self.assertAlmostEqual(x[-1, :, 0].var(), 1., delta=.05)

    def test_ou_ensemble(self):
        a = np.array([[-.8, .4], [-1., -.2]])
        b = np.array([[.7], [1.]])
        v = np.array([.1, -.4])
        r = sp.sde.linear(a, b, v, dt=.2, steps=6, paths=12000, stride=3, workers=4,
                          store=False, seed=9)
        f, _, q = sp.linear_transition(a, b, dt=1.2)
        np.testing.assert_allclose(r.mean[-1], f @ v, atol=.025)
        np.testing.assert_allclose(r.covariance[-1], q, atol=.025)

    def test_correlated_shared_draws(self):
        a = np.array([[-1., 1.], [-2., -.5]])
        b = np.array([[.3, 1., 0.], [.6, 0., 1.]])
        c = np.array([.5, -.6])
        root = np.array([[1., .2, 0], [.2, 2., 0], [0, 0, .3]])
        z = np.random.default_rng(12).standard_normal((30, 17, 3))
        for method in ("euler", "heun"):
            args = dict(dt=.02, steps=30, paths=17, method=method, stride=3)
            x = sp.sde.linear(a, b, [1., 2.], bias=c, driver_cov=root@root.T,
                              workers=3, noise=z, **args)
            y = sp.solve_vector(lambda x, t: x@a.T+c, b, [1., 2.], noise=z@root.T, **args)
            np.testing.assert_allclose(x.x, y.x, atol=2e-14)

    def test_invalid(self):
        args = dict(drift=[[-1.]], diffusion=[[.3]], x0=[1.], dt=.1, steps=2)
        for bad in (dict(drift=[1]), dict(diffusion=[1]), dict(bias=[0, 1]), dict(x0=[0, 1]),
                    dict(driver_cov=[[-1.]]), dict(driver_cov=np.eye(2)), dict(stride=3),
                    dict(noise=np.zeros((2, 1, 1)), seed=1), dict(method="milstein"),
                    dict(workers=0), dict(workers=257), dict(store="False")):
            with self.assertRaises(ValueError):
                sp.sde.linear(**{**args, **bad})


class Nonlinear(unittest.TestCase):
    def test_polynomial_noise(self):
        z = np.random.default_rng(12).normal(size=(200, 32))
        for method in ("euler", "milstein", "heun"):
            kw = dict(dt=.004, steps=200, paths=32, noise=z, method=method, stride=4)
            x = sp.polynomial_sde([.1, .8, 0., -1.], [.3, .1, .02], 1., workers=3, **kw)
            y = sp.sde.solve(lambda x, t: .1+.8*x-x**3, lambda x, t: .3+.1*x+.02*x*x,
                             1., diffusion_dx=(lambda x, t: .1+.04*x) if method=="milstein"
                             else None, **kw)
            np.testing.assert_allclose(x.x, y.x, atol=1.e-14)

    def test_vector_heun_per_path(self):
        p, h = 9, .04
        z = np.random.default_rng(10).standard_normal((1, p, 1))
        x = np.arange(p*2).reshape(p, 2)*.1
        f = lambda x, t: -x+t
        g = lambda x, t: (x[:, ::-1]+2*t)[..., None]
        kw = dict(dt=h, steps=1, paths=p, noise=z)
        dw = z[0]*np.sqrt(h)
        dx = -h*x+x[:, ::-1]*dw
        pred = x+dx
        out = sp.sde.solve_vector(f, g, x, method="heun", **kw)
        expected = x+.5*(dx+h*f(pred, h)+g(pred, h)[..., 0]*dw)
        np.testing.assert_allclose(out.x[-1], expected)
        self.assertTrue(x.flags.writeable)
        for bad in (dict(diffusion=np.sqrt(2.)), dict(method="milstein"),
                    dict(noise=z[:, :, 0]), dict(drift=lambda x,t: np.nan),
                    dict(diffusion=lambda x,t: np.empty((1, 2, 1)))):
            with self.assertRaises(ValueError):
                sp.solve_vector(x0=x, **{**kw, "drift": f, "diffusion": g, **bad})

    def test_invalid_polynomial(self):
        for changes in (dict(drift=[]), dict(diffusion=[1j]), dict(method="bad"),
                        dict(x0=np.nan), dict(noise=np.zeros((10, 2)))):
            args = dict(drift=0., diffusion=1., x0=0., dt=.1, steps=10)
            with self.assertRaises(ValueError):
                sp.sde.polynomial(**{**args, **changes})
        with self.assertRaises(OverflowError):
            sp.sde.polynomial([0, 0, 1.], 0., 1e100, steps=10, dt=1., workers=2, paths=20)


class Reductions(unittest.TestCase):
    def test_parallel_stride_and_online(self):
        for fn, args in ((sp.sde.polynomial, ([0., -1.], [.3, .2], 1.)),
                         (sp.sde.linear, ([[-1., .2], [0., -.7]], [[1.], [.5]], [1., -1.]))):
            kw = dict(dt=.01, steps=60, paths=1101, seed=7)
            full = fn(*args, **kw)
            saved = fn(*args, **kw, stride=5, workers=4)
            np.testing.assert_array_equal(saved.x, full.x[::5])
            np.testing.assert_allclose(saved.t, full.t[::5])
            np.testing.assert_array_equal(fn(*args, **{**kw, "paths": 17}).x, full.x[:, :17])
            stats = fn(*args, **kw, stride=5, workers=3, store=False)
            other = fn(*args, **kw, stride=5, store=False)
            np.testing.assert_array_equal(stats.mean, other.mean)
            np.testing.assert_array_equal(stats.covariance, other.covariance)
            x = saved.x.reshape(len(saved.t), stats.count, -1)
            np.testing.assert_allclose(stats.mean, x.mean(1), atol=1.e-14)
            centered = x-x.mean(1, keepdims=True)
            cov = centered.transpose(0, 2, 1) @ centered/stats.count
            np.testing.assert_allclose(stats.covariance, cov, atol=1.e-14)
            np.testing.assert_allclose(stats.sem, x.std(1, ddof=1)/np.sqrt(stats.count), atol=1.e-14)

    def test_single_path(self):
        r = sp.polynomial_sde(0., 0., 1e200, dt=.5, steps=4, store=False)
        np.testing.assert_equal(r.variance, 0.)
        with self.assertRaises(ValueError):
            _ = r.sem


class NativeInnovations(unittest.TestCase):
    def test_gaussian_bulk_tails_and_streams(self):
        from scipy.stats import norm

        x = sp.sde.polynomial(0., 1., 0., dt=1., steps=4096, paths=512, seed=1978, workers=4)
        z = np.diff(x.x, axis=0)
        self.assertAlmostEqual(z.mean(), 0., delta=.004)
        self.assertAlmostEqual(z.var(), 1., delta=.006)
        self.assertAlmostEqual(np.mean((z*z)**2), 3., delta=.04)
        self.assertLess(abs(np.mean(z[1:]*z[:-1])), .004)
        self.assertLess(abs(np.mean(z[:, 1:]*z[:, :-1])), .004)
        # Exercise the rejection sampler beyond the last rectangular strip.
        for a in (3.442619855899, 4.):
            target = norm.sf(a)*z.size
            for tail in (z > a, z < -a):
                self.assertLess(abs(tail.sum()-target), 5*np.sqrt(target))
        edges = norm.ppf(np.linspace(0., 1., 129))
        counts = np.histogram(z, bins=edges)[0]
        self.assertLess(np.sum((counts-counts.mean())**2/counts.mean()), 220.)
