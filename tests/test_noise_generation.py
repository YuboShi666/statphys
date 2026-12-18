"""Distributional checks for Gaussian spectral synthesis and impulse noise."""
import unittest

import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import periodogram

import statphys as sp


class GaussianRecords(unittest.TestCase):
    def test_covariance_is_nonperiodic(self):
        c = np.exp(-np.arange(8)*.5)
        for source in (c, lambda lag: np.exp(-lag)):
            gen = sp.GaussianNoise(8, dt=.5, covariance=source)
            self.assertEqual(gen.method, "embedding")
            x = gen.sample(30000, mean=2., seed=8)
            self.assertEqual(x.shape, (8, 30000))
            np.testing.assert_allclose(x.mean(axis=1), 2., atol=.025)
            np.testing.assert_allclose(np.cov(x), toeplitz(c), atol=.025)
            self.assertLess(np.corrcoef(x[[0,-1]])[0,1], .06)

    def test_nonembeddable_and_singular(self):
        # Valid 3 by 3 Toeplitz matrix, but negative Nyquist eigenvalue on a 4-cycle.
        c = [1., .7, 0.]
        gen = sp.GaussianNoise(3, dt=1., covariance=c)
        self.assertEqual(gen.method, "dense")
        np.testing.assert_allclose(np.cov(gen.sample(24000, seed=79)), toeplitz(c), atol=.025)
        with self.assertRaises(ValueError):
            sp.GaussianNoise(3, dt=1., covariance=c, method="fft")
        x = sp.gaussian_noise(7, dt=1., covariance=np.ones(7), paths=2000, seed=23)
        np.testing.assert_allclose(np.diff(x, axis=0), 0., atol=1e-12)
        self.assertAlmostEqual(x[0].var(), 1., delta=.08)
        np.testing.assert_array_equal(sp.gaussian_noise(1, dt=1., covariance=[0.]), [[0.]])

    def test_embedding_extension_and_batch_order(self):
        # At three samples a broad squared-exponential can require a longer embedding.
        gen = sp.GaussianNoise(4, dt=1., covariance=lambda t: np.exp(-.12*t*t), method="fft")
        a = gen.sample(17, batch_size=1, seed=21)
        b = gen.sample(17, batch_size=6, seed=21)
        np.testing.assert_allclose(a, b, atol=1e-13)
        self.assertEqual(gen.method, "embedding")

    def test_psd_normalization_and_nyquist(self):
        for n in (1, 2, 15, 16):
            dt = .25
            psd = np.linspace(.2, 1., n//2+1)
            x = sp.noise.generate("psd", samples=n, psd=psd, dt=dt, seed=42, paths=20000)
            f, density = periodogram(x, fs=1/dt, axis=0, detrend=False)
            np.testing.assert_allclose(f, np.fft.rfftfreq(n, dt))
            np.testing.assert_allclose(density.mean(axis=1), psd, rtol=.04)
            self.assertAlmostEqual(np.mean(x*x)/(psd.sum()/(n*dt)), 1., delta=.04)
        x = sp.gaussian_noise(64, dt=.1, psd=lambda f: (f == 5.)*1., seed=1)
        np.testing.assert_allclose(x[1:]+x[:-1], 0., atol=1e-14)

    def test_channel_covariance(self):
        c = [[1., .5], [.5, 2.]]
        x = sp.noise.generate("correlated", samples=25000, dt=.01, paths=2,
                              mean=[1,2], covariance=c, seed=5)
        self.assertEqual(x.shape, (25000, 2, 2))
        np.testing.assert_allclose(x.mean((0, 1)), [1,2], atol=.02)
        np.testing.assert_allclose(np.cov(x.reshape(-1, 2).T), c, atol=.04)
        y = sp.correlated_noise(20, dt=1., covariance=[[1,1],[1,1]], seed=9)
        np.testing.assert_allclose(y[..., 0], y[..., 1])

    def test_invalid_laws(self):
        for c in ([1,.9,-.9], [1,2,3], [1, np.nan, 0], [-1,0,0],
                  [1.e-18, .9e-18, -.9e-18], [1.,2.], [1.,1j,1.]):
            with self.assertRaises(ValueError):
                sp.gaussian_noise(3, dt=.1, covariance=c)
        for psd in ([-1., 0], [np.inf,1], [0,1,2]):
            with self.assertRaises(ValueError):
                sp.gaussian_noise(3, dt=.1, psd=psd)
        for c in ([[1,1],[0,1]], [[1,2],[2,1]], [1,1]):
            with self.assertRaises(ValueError):
                sp.correlated_noise(3, dt=1., covariance=c)
        with self.assertRaises(ValueError):
            sp.GaussianNoise(3, dt=1., psd=[1.,0.], covariance=[1.,0.,0.])
        with self.assertRaises(ValueError):
            sp.noise.generate("unknown", samples=10, dt=1.)
        with self.assertRaises(ValueError):
            sp.noise.generate("psd", samples=10, dt=1., covariance=np.ones(10))


class OtherNoise(unittest.TestCase):
    def test_stationary_ou(self):
        x = sp.ou_noise(6, dt=.25, rate=2., std=1.5, mean=.3, paths=30000, seed=9)
        np.testing.assert_allclose(x.mean(axis=1), .3, atol=.03)
        np.testing.assert_allclose(np.cov(x), toeplitz(2.25*np.exp(-.5*np.arange(6))), atol=.05)

    def test_public_generators(self):
        cases = dict(white={}, ou={"rate": .2}, poisson={"rate": .1},
                     fractional={"hurst": .4}, powerlaw={"exponent": 1.5},
                     shot={"rate": 1., "decay": .6}, telegraph={"rate": 1.},
                     fluctuators={"rates": [.5,2], "amplitudes": [1.,1.]})
        for kind, params in cases.items():
            kwargs = dict(dt=.03, samples=201, paths=5, seed=99, **params)
            x = sp.noise.generate(kind, **kwargs)
            self.assertEqual(x.shape, (201, 5))
            np.testing.assert_array_equal(sp.noise.generate(kind, **kwargs), x)

    def test_multiple_shots_in_one_interval(self):
        # A continuous-time Poisson integral has known transient cumulants.
        r, d, h, a = 11., .6, .75, 1.3
        x = sp.shot_noise(4, dt=h, rate=r, decay=d, amplitude=a,
                          initial=.8, paths=30000, seed=16)
        t = np.arange(4)*h
        np.testing.assert_allclose(x.mean(1), .8*np.exp(-d*t)+a*r/d*(-np.expm1(-d*t)), atol=.08)
        np.testing.assert_allclose(x.var(1), a*a*r/(2*d)*(-np.expm1(-2*d*t)), rtol=.035, atol=1e-14)
        y = sp.shot_noise(5, dt=.5, rate=0., decay=2., initial=-1.)
        np.testing.assert_allclose(y[:,0], -np.exp(-np.arange(5)))
        with self.assertRaises(RuntimeError):
            sp.shot_noise(4, dt=1., rate=100., decay=.4, max_events=1, seed=11)
