"""Spectral, trajectory and importance-sampling checks for Markov observables."""
import unittest

import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson, skellam

import statphys as sp


class Fluctuations(unittest.TestCase):
    def setUp(self):
        self.r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
        self.g = self.r-self.r.T

    def test_ring_symmetry(self):
        r, g = self.r, self.g
        stats = sp.current_statistics(r, g)
        self.assertAlmostEqual(stats.mean, 1.)
        self.assertAlmostEqual(stats.variance_rate, 3.)
        self.assertAlmostEqual(sp.thermodynamic_uncertainty(r, g), 3*np.log(2.))
        for s in (-.9, -.2, 0., .7):
            f = sp.doob_transform(r, g, s)
            self.assertAlmostEqual(f.current, 2*np.exp(s)-np.exp(-s))
            self.assertAlmostEqual(f.scgf, sp.jump_scgf(r, g, -s-np.log(2.)))
            self.assertAlmostEqual(f.rate, sp.jump_rate_function(r, g, f.current))
            np.testing.assert_allclose(f.rates, r*np.exp(s*g), atol=1.e-13)
        self.assertAlmostEqual(sp.jump_rate_function(r, g, 1.), 0.)
        self.assertAlmostEqual(sp.jump_rate_function(r, g, -1.), np.log(2.))

    def test_occupation_and_gauge(self):
        r, v = [[0., 2.], [3., 0.]], np.array([1., 0.])
        stats = sp.current_statistics(r, None, state_values=v)
        self.assertAlmostEqual(stats.mean, .6)
        self.assertAlmostEqual(stats.variance_rate, 2*.6*.4/5)
        # A gradient adds only a boundary term to the observable.
        potential = np.array([1., .2, -.4])
        g = self.g+potential[None, :]-potential[:, None]
        stats = sp.current_statistics(self.r, g)
        self.assertAlmostEqual(stats.variance_rate, 3.)
        self.assertAlmostEqual(sp.jump_scgf(self.r, g, .5), sp.jump_scgf(self.r, self.g, .5))

    def test_nonuniform_doob_identity(self):
        r = np.array([[0., .4, 3.], [2., 0., 1.], [1., 4., 0.]])
        v = [.8, .2, -.5]
        s = -.48
        f = sp.doob_transform(r, self.g, s, state_values=v)
        op = sp.tilted_generator(r, self.g, s, state_values=v)
        np.testing.assert_allclose(op@f.right, f.scgf*f.right, atol=1.e-12)
        np.testing.assert_allclose(op*f.right[None, :]/f.right[:, None]-np.eye(3)*f.scgf,
                                   sp.rate_matrix(f.rates), atol=1.e-12)
        a = sp.gillespie_ensemble(r, [.5, .25, .25], 3., increments=self.g, state_values=v,
                                  proposal=f.rates, seed=2, paths=1028, workers=3)
        exact = (f.scgf*a.end-s*a.observable+np.log(f.right[a.initial]/f.right[a.final]))
        np.testing.assert_allclose(a.log_weight, exact, atol=1.e-12)
        stats = sp.current_statistics(r, self.g, state_values=v)
        h = 1.e-4
        left, right = [sp.jump_scgf(r, self.g, b, state_values=v) for b in (-h, h)]
        self.assertAlmostEqual(stats.mean, (right-left)/(2*h), delta=1e-7)
        self.assertAlmostEqual(stats.variance_rate, (right+left)/h**2, delta=1e-5)

    def test_invalid_observables(self):
        with self.assertRaises(ValueError):
            sp.current_statistics([[0., 1.], [0., 0.]], None)
        with self.assertRaises(ValueError):
            sp.thermodynamic_uncertainty(self.r, self.r)
        with self.assertRaises(ValueError):
            sp.thermodynamic_uncertainty(self.r+self.r.T, self.g)
        with self.assertRaises(ValueError):
            sp.jump_rate_function(self.r, self.g, 10., bracket=(-.1, .1))
        with self.assertRaises(ValueError):
            sp.jump_scgf(self.r, np.eye(3), 1.)

    def test_rare_tail(self):
        # Current >= 3.5 over 20 units means N+ - N- >= 70, including equality.
        j, t = 3.5, 20.
        k = int(j*t)
        s = np.log((j+np.sqrt(j*j+8.))/4.)
        p = sp.current_tail(self.r, self.g, 0, t, threshold=j, bias=s,
                            paths=12000, seed=483, workers=3)
        target = skellam.cdf(-k, t, 2*t)
        m = np.arange(200)
        independent = poisson.pmf(m, t) @ poisson.sf(m+k-1, 2*t)
        self.assertAlmostEqual(target/independent, 1., delta=1e-11)
        self.assertLess(abs(p.probability-target), 5*p.sem)
        self.assertGreater(p.effective_hits, 500)
        self.assertLess(p.relative_error, .05)

    def test_importance_statistics(self):
        hit = np.array([True, False, True, True, False])
        w = np.array([.2, 1., 3., .4, 1.1])
        r = sp.importance_probability(hit, np.log(w))
        self.assertAlmostEqual(r.probability, (hit*w).mean())
        self.assertAlmostEqual(r.sem, (hit*w).std(ddof=1)/np.sqrt(len(hit)))
        self.assertAlmostEqual(r.relative_error, r.sem/r.probability)
        tiny = sp.importance_probability([True, True], [-1000., -1000.])
        self.assertEqual(tiny.log_probability, -1000.)
        self.assertEqual(tiny.sem, 0.)
        no_hits = sp.importance_probability([False, False], [0., 0.])
        self.assertEqual(no_hits.hits, 0)
        self.assertTrue(np.isnan(no_hits.sem))
        with self.assertRaises(ValueError):
            sp.importance_probability([1, 0], [0., 0.])


class Driving(unittest.TestCase):
    def setUp(self):
        self.r = np.array([[[0., 1.], [3., 0.]], [[0., 2.], [1., 0.]],
                           [[0., 3.], [2., 0.]]])
        self.t = [.4, .7, 1.]
        self.p = sp.stationary(self.r[0])

    def test_stage_entropy(self):
        r = sp.protocol_gillespie(self.r, self.t, self.p, seed=4)
        np.testing.assert_allclose(r.switches, [.4, 1.1])
        self.assertEqual(len(r.stages), len(r.t)-1)
        np.testing.assert_equal(r.stages, np.searchsorted(r.switches, r.t[1:]))
        law = self.p
        for rates, width in zip(self.r, self.t):
            law = law @ expm(width*sp.rate_matrix(rates))
        budget = sp.entropy_budget(r, initial=self.p, final=law)
        expected = 0.
        for i, j, k in zip(r.states, r.states[1:], r.stages):
            expected += np.log(self.r[k, i, j]/self.r[k, j, i])
        self.assertAlmostEqual(budget.medium, expected)
        self.assertAlmostEqual(budget.system, np.log(self.p[r.states[0]]/law[r.states[-1]]))
        self.assertAlmostEqual(budget.total, sp.trajectory_entropy(r, initial=self.p, final=law))
        with self.assertRaises(ValueError):
            sp.trajectory_entropy(r)

    def test_hatano_sasa_identity(self):
        # Sum the switch-state law exactly. The average of exp(-Y) must be one.
        step = expm(self.t[1]*sp.rate_matrix(self.r[1]))
        expectation = 0.
        for i in range(2):
            for j in range(2):
                path = sp.ProtocolPath(np.array([0., .8]), np.array([i, j]), 2.1, 2, self.r,
                                       np.array([.4, 1.1]), np.array([1]))
                expectation += self.p[i]*step[i, j]*np.exp(-sp.hatano_sasa(path))
        self.assertAlmostEqual(expectation, 1.)

    def test_switch_releases_absorbed_state(self):
        rates = [[[0., 0.], [0., 0.]], [[0., 100.], [0., 0.]]]
        path = sp.protocol_gillespie(rates, [2., 3.], 0, seed=5, max_events=1)
        self.assertGreater(path.t[1], 2.)
        np.testing.assert_equal(path.states, [0, 1])
        self.assertTrue(np.isinf(sp.trajectory_entropy(path, initial=[1, 0], final=[0, 1])))
        with self.assertRaises(RuntimeError):
            sp.protocol_gillespie(self.r, [20.]*3, 0, seed=7, max_events=2)
        with self.assertRaises(ValueError):
            sp.hatano_sasa(path)


class FiniteWindows(unittest.TestCase):
    def test_lower_tail_and_no_change_of_law(self):
        r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
        g = r-r.T
        args = dict(paths=2048, seed=5, workers=3)
        ordinary = sp.gillespie_ensemble(r, 0, 2., increments=g, **args)
        p = sp.current_tail(r, g, 0, 2., threshold=0., bias=0., side="below", **args)
        self.assertAlmostEqual(p.probability, (ordinary.observable <= 0.).mean())
        self.assertAlmostEqual(p.sem, (ordinary.observable <= 0.).std(ddof=1)/np.sqrt(p.paths))

    def test_integral_fluctuation_identity(self):
        # For a stationary ring the entropy is log(2) times the signed count.
        r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
        p = sp.stationary(r)
        entropy = (r-r.T)*np.log(2.)
        tilted = sp.tilted_generator(r, entropy, -1.)
        self.assertAlmostEqual((p @ expm(3.*tilted)).sum(), 1.)
        path = sp.gillespie(r, p, 20., seed=13)
        budget = sp.entropy_budget(path, r)
        self.assertAlmostEqual(budget.system, 0.)
        self.assertAlmostEqual(budget.total, (path.counts()*entropy).sum())
