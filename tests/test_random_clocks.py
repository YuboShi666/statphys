"""Physical limits for point processes, walks and jump-diffusions."""
import unittest

import numpy as np

import statphys as sp


class RandomClocks(unittest.TestCase):
    def test_poisson_clocks(self):
        kw = dict(steps=5, dt=.25, paths=24000, seed=32)
        result = sp.poisson_process(**kw, cumulative_rate=lambda t: 2*t*t)
        rate = np.diff(2*result.t**2)/.25
        np.testing.assert_array_equal(result.x, sp.poisson_process(**kw, rate=rate).x)
        self.assertEqual(result.x.dtype, np.int64)
        np.testing.assert_allclose(result.x.mean(1), 2*result.t**2, atol=.04)
        np.testing.assert_allclose(result.x.var(1), 2*result.t**2, atol=.06)
        a = sp.poisson_process(2, dt=1., rate=[[0.,10.],[20.,0.]], paths=2, seed=42)
        self.assertEqual(a.x[1,0], 0)
        self.assertEqual(a.x[-1,1], a.x[1,1])
        with self.assertRaises(ValueError):
            sp.poisson_process(2, dt=.5, cumulative_rate=[0,2,1])
        with self.assertRaises(ValueError):
            sp.poisson_process(2, dt=.5, rate=-1.)

    def test_thinning(self):
        # Intensity proportional to time gives the normalized density 2t on [0,1].
        x = sp.poisson_arrivals(1., rate=lambda t: 60000*t, upper_bound=60000, seed=1)
        self.assertLess(abs(len(x)-30000), 900)
        self.assertAlmostEqual(x.mean(), 2/3, delta=.01)
        self.assertTrue((np.diff(x) > 0).all())
        self.assertEqual(len(sp.poisson_arrivals(5, rate=0.)), 0)
        with self.assertRaises(ValueError):
            sp.poisson_arrivals(2., rate=lambda t: -t, upper_bound=100, seed=4)
        with self.assertRaises(ValueError):
            sp.poisson_arrivals(2., rate=lambda t: 12, upper_bound=10, seed=4)
        with self.assertRaises(RuntimeError):
            sp.poisson_arrivals(5., rate=200., max_events=3, seed=3)

    def test_renewal_and_walk(self):
        def waits(rng, n):
            return np.full(n, .5)

        def jumps(rng, n):
            return np.full(n, -2.)

        np.testing.assert_array_equal(sp.renewal_times(1., waiting=waits, max_events=2), [.5,1.])
        r = sp.continuous_time_random_walk(5, dt=.25, waiting=waits, jump=jumps)
        np.testing.assert_array_equal(r.x[:,0], [0,0,-2,-2,-4,-4])
        with self.assertRaises(RuntimeError):
            sp.renewal_times(1.5, waiting=waits, max_events=2)
        with self.assertRaises(ValueError):
            sp.renewal_times(1., waiting=lambda rng, n: np.zeros(n))
        kw = dict(steps=20, dt=.25, rate=3., paths=10, seed=103)
        np.testing.assert_array_equal(sp.compound_poisson(**kw, jump=jumps).x,
                                      -2*sp.poisson_process(**kw).x)
        with self.assertRaises(RuntimeError):
            sp.compound_poisson(**kw, jump=jumps, max_events=1)

    def test_discrete_transition(self):
        P = [[.8,.2],[.4,.6]]
        r = sp.markov_chain(P, 0, steps=8, paths=30000, seed=9)
        np.testing.assert_allclose(r.x.mean(1), (1-.4**np.arange(9))/3, atol=.012)
        np.testing.assert_equal(r.x, sp.markov_chain(P, 0, steps=8, paths=30000, seed=9).x)
        flip = sp.markov_chain([[0,1],[1,0]], [0.,1.], steps=4, dt=.2)
        np.testing.assert_equal(flip.x[:,0], [1,0,1,0,1])
        for bad in ([[.5,.4],[.1,.9]], [[1,0],[2,-1]], [[1,0]]):
            with self.assertRaises(ValueError):
                sp.markov_chain(bad, 0, steps=1)
        with self.assertRaises(ValueError):
            sp.markov_chain(P, 2, steps=1)

    def test_diffusion_with_jumps(self):
        x = sp.jump_diffusion(4, dt=.25, drift=.6, diffusion=.3, rate=3.,
                              jump_mean=.7, jump_std=.4, paths=30000, seed=24).x
        self.assertAlmostEqual(x[-1].mean(), .6+3*.7, delta=.04)
        self.assertAlmostEqual(x[-1].var(), .6+3*(.4**2+.7**2), delta=.065)
        self.assertTrue(np.isfinite(x).all())


class Motion(unittest.TestCase):
    def test_bridge(self):
        r = sp.brownian_bridge(8, start=3., end=-2., dt=.25, diffusion=.6,
                               paths=30000, seed=4)
        np.testing.assert_array_equal(r.x[0], 3.)
        np.testing.assert_array_equal(r.x[-1], -2.)
        np.testing.assert_allclose(r.x.mean(1), 3-2.5*r.t, atol=.018)
        t = r.t
        exact = 1.2*(np.minimum.outer(t,t)-np.outer(t,t)/2)
        np.testing.assert_allclose(np.cov(r.x), exact, atol=.017)

    def test_reset(self):
        r = sp.resetting_brownian(12, dt=.25, rate=1.3, diffusion=.7, paths=30000, seed=12)
        np.testing.assert_allclose(r.x.var(1), 1.4*(-np.expm1(-1.3*r.t))/1.3,
                                   rtol=.035, atol=1e-14)
        z = sp.resetting_brownian(3, dt=.4, rate=0., diffusion=0., initial=12., seed=23)
        np.testing.assert_equal(z.x, 12.)

    def test_persistent_motion(self):
        r = sp.telegraph_walk(5, dt=.6, rate=2., speed=1.5, paths=30000, seed=40)
        self.assertLessEqual(np.max(abs(np.diff(r.x, axis=0))), .9+1e-12)
        np.testing.assert_allclose(r.x.var(axis=1), 1.5**2/2*(r.t+np.expm1(-4*r.t)/4),
                                   rtol=.04, atol=1e-14)
        z = sp.telegraph_walk(8, dt=.5, rate=0, speed=2, paths=20, seed=5)
        np.testing.assert_equal(abs(z.x[-1]), 8.)
