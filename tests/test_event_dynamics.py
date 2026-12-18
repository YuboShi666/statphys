"""Event clocks, compact trajectory reductions and boundary conditions."""
import unittest

import numpy as np

import statphys as sp


class Ensemble(unittest.TestCase):
    def setUp(self):
        self.r = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
        self.g = self.r - self.r.T

    def test_workers_and_prefix(self):
        kw = dict(paths=113, increments=self.g, state_values=[3., -1., .5], seed=987,
                  proposal=self.r.T)
        a = sp.gillespie_ensemble(self.r, [.3, .3, .4], 4., **kw)
        b = sp.gillespie_ensemble(self.r, [.3, .3, .4], 4., workers=4, **kw)
        kw["paths"] = 11
        c = sp.gillespie_ensemble(self.r, [.3, .3, .4], 4., workers=2, **kw)
        for attr in ("initial", "final", "dwell", "events", "observable", "log_weight"):
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
            np.testing.assert_allclose(getattr(a, attr)[:11], getattr(c, attr), atol=1.e-14)
        np.testing.assert_allclose(a.dwell.sum(1), 4.)
        np.testing.assert_allclose(a.occupation.sum(1), 1.)

    def test_ring_statistics(self):
        a = sp.gillespie_ensemble(self.r, 0, 5., paths=10000, increments=self.g,
                                  seed=9, workers=3)
        self.assertAlmostEqual(a.current.mean(), 1., delta=.035)
        self.assertAlmostEqual(a.observable.var(), 15., delta=.8)
        self.assertAlmostEqual(a.events.mean(), 15., delta=.2)
        np.testing.assert_equal(a.log_weight, 0.)
        np.testing.assert_array_equal(a.observable % 3, a.final)

    def test_censored_likelihood_and_absorption(self):
        r = np.array([[0., 2.], [0., 0.]])
        a = sp.gillespie_ensemble(r, 0, 1., paths=4000, proposal=r/2, seed=7,
                                  increments=[[0., 3.], [0., 0.]], state_values=[1., 0.])
        np.testing.assert_allclose(a.observable, 3*a.final+a.dwell[:, 0])
        np.testing.assert_allclose(a.log_weight, a.final*np.log(2)-a.dwell[:, 0])
        np.testing.assert_equal(a.events, a.final)
        np.testing.assert_allclose(a.log_weight[a.events == 0], -1.)
        self.assertAlmostEqual(np.exp(a.log_weight).mean(), 1., delta=.03)
        self.assertAlmostEqual((np.exp(a.log_weight)*a.final).mean(), 1.-np.exp(-2), delta=.03)

    def test_invalid(self):
        for bad in (dict(increments=np.eye(3)), dict(proposal=np.zeros((3, 3))),
                    dict(state_values=[1]), dict(workers=0), dict(paths=0), dict(proposal=self.r*1j)):
            with self.assertRaises(ValueError):
                sp.gillespie_ensemble(self.r, 0, 1., **{"paths": 5, **bad})
        with self.assertRaises(RuntimeError):
            sp.gillespie_ensemble(self.r, 0, 100., paths=4, workers=2, max_events=1, seed=2)


class IntegerJumps(unittest.TestCase):
    def test_affine_particle_exchange(self):
        rates = sp.AffineRates([0., 0.], [[.5, 0.], [0., 1.]])
        changes = [[-1, 1], [1, -1]]
        path = sp.jump_process([30, 0], changes, rates, 3000., seed=55)
        np.testing.assert_equal(path.x.sum(1), 30)
        self.assertTrue((path.x >= 0).all())
        np.testing.assert_equal(np.diff(path.x, axis=0), np.asarray(changes)[path.channels])
        np.testing.assert_allclose(path.time_average(), [20., 10.], atol=.2)
        other = sp.jump_process([30, 0], changes, rates, 3000., seed=55)
        np.testing.assert_equal(path.t, other.t)
        np.testing.assert_equal(path.x, other.x)

    def test_affine_boundaries(self):
        p = sp.jump_process([1], [[-1], [2]], sp.AffineRates([0, 0], [[1.], [0.]]),
                            100., seed=3, max_events=1)
        np.testing.assert_equal(p.x[:, 0], [1, 0])
        self.assertAlmostEqual(p.time_average()[0], p.t[-1]/p.end)
        for bad in (sp.AffineRates([-1], [[0]]), sp.AffineRates([1], [[0, 1]])):
            with self.assertRaises(ValueError):
                sp.jump_process([1], [[1]], bad, 1.)
        with self.assertRaises(RuntimeError):
            sp.jump_process([1], [[1]], sp.AffineRates([10], [[0]]), 10., seed=71, max_events=1)
        with self.assertRaises(OverflowError):
            sp.jump_process([2**63-1], [[1]], sp.AffineRates([10], [[0]]), 50., seed=9)

    def test_poisson_leap_moments_and_stride(self):
        kw = dict(steps=10, dt=.1, seed=90, paths=10000)
        args = ([0], [[1], [-1]], [5., 2.])
        x = sp.tau_leap(*args, lower_bound=None, **kw)
        y = sp.tau_leap(*args, lower_bound=None, stride=2, **kw)
        np.testing.assert_equal(x.x[::2], y.x)
        self.assertAlmostEqual(x.x[-1].mean(), 3., delta=.1)
        self.assertAlmostEqual(x.x[-1].var(), 7., delta=.35)

    def test_leap_bias(self):
        # Exact linear mean decays as exp(-t). Euler's frozen hazards give (1-h)^n.
        a = sp.AffineRates([0.], [[1.]])
        errors = []
        for n in (4, 8, 16):
            r = sp.tau_leap([2000], [[-1]], a, dt=1/n, steps=n, paths=4096, seed=11)
            mean = r.x[-1].mean()/2000
            self.assertAlmostEqual(mean, (1.-1/n)**n, delta=.001)
            errors.append(abs(mean-np.exp(-1.)))
        self.assertGreater(errors[0]/errors[-1], 3.7)

    def test_reject_unphysical_leap(self):
        with self.assertRaisesRegex(ValueError, "lower_bound"):
            sp.tau_leap([1], [[-1]], [100.], dt=1., steps=1, seed=1)
        with self.assertRaises(OverflowError):
            sp.tau_leap([2**63-1], [[1]], [100.], dt=1., steps=1, seed=1)
        with self.assertRaises(ValueError):
            sp.tau_leap([0], [[1]], [-1.], dt=1., steps=1)


class Clocks(unittest.TestCase):
    def test_semi_markov(self):
        # Deterministic waits of one and three. End in an incomplete dwell.
        r = sp.semi_markov([[0, 1], [1, 0]], 0, 6., waiting=lambda rng,i,j: 3.-2*j)
        np.testing.assert_equal(r.t, [0, 1, 4, 5])
        np.testing.assert_equal(r.at([1., 4., 6.]), [1, 0, 1])
        np.testing.assert_allclose(r.occupation(), [1/3, 2/3])
        np.testing.assert_equal(r.counts(), [[0, 2], [1, 0]])
        with self.assertRaises(ValueError):
            sp.trajectory_entropy(r, [[0, 1], [1, 0]])

    def test_semi_markov_absorption(self):
        r = sp.semi_markov([[0, 1], [0, 0]], [1., 0.], 5., waiting=lambda *args: 1.)
        np.testing.assert_equal(r.states, [0, 1])
        with self.assertRaises(ValueError):
            sp.semi_markov([[1.]], 0, 1., waiting=lambda *args: 0.)
        with self.assertRaises(RuntimeError):
            sp.semi_markov([[1.]], 0, 1., waiting=lambda *args: .1, max_events=2)

    def test_hawkes_likelihood(self):
        mu = np.array([.4, .7])
        a = np.array([[.1, .3], [.25, .2]])
        z = np.array([.2, 0.])
        beta, end = 1.6, 40.
        path = sp.hawkes(end, baseline=mu, branching=a, decay=beta, initial_excess=z, seed=21)
        self.assertTrue((np.diff(path.t) > 0.).all())
        for k, (t, j) in enumerate(zip(path.t, path.marks)):
            past = np.exp(-beta*(t-path.t[:k]))
            expected = mu[j]+z[j]*np.exp(-beta*t)+beta*(a[j, path.marks[:k]] @ past)
            self.assertAlmostEqual(path.pre_intensity[k], expected)
        integral = mu.sum()*end+z.sum()*(-np.expm1(-beta*end))/beta
        integral += a[:, path.marks].sum(0) @ (-np.expm1(-beta*(end-path.t)))
        self.assertAlmostEqual(path.compensator, integral)
        self.assertAlmostEqual(path.log_likelihood, np.log(path.pre_intensity).sum()-integral)

    def test_hawkes_finite_mean(self):
        args = dict(baseline=[.8, .25], branching=[[.2, .05], [.35, .1]], decay=1.4)
        rng = np.random.default_rng(10)
        counts = np.array([sp.hawkes(4., seed=rng, **args).counts() for _ in range(3000)])
        expected = sp.hawkes_mean(4., **args)
        self.assertTrue(np.all(abs(counts.mean(0)-expected) < 5*counts.std(0)/np.sqrt(len(counts))))
        # Critical scalar process has E[lambda(t)] = mu*(1+beta*t).
        self.assertAlmostEqual(sp.hawkes_mean(2., baseline=1., branching=1., decay=2.)[0], 6.)

    def test_poisson_limit_and_empty_history(self):
        kw = dict(baseline=3., branching=0., decay=.7, seed=18)
        r = sp.hawkes(5000., **kw)
        self.assertAlmostEqual(r.rescaled_waits.mean(), 1., delta=.035)
        np.testing.assert_allclose(r.pre_intensity, 3.)
        np.testing.assert_equal(r.t, sp.hawkes(5000., **kw).t)
        self.assertAlmostEqual(r.compensator, 15000., places=8)
        z = sp.hawkes(1., baseline=0., branching=.2, decay=.3)
        self.assertEqual((len(z.t), z.log_likelihood), (0, 0.))
        with self.assertRaises(RuntimeError):
            sp.hawkes(5000., **kw, max_events=3)
        with self.assertRaises(ValueError):
            sp.hawkes(10., baseline=[.1, .2], branching=-1., decay=1.)

    def test_excitation_without_background(self):
        # For an initial excess z and no offspring, integrated intensity is finite.
        end, z, beta = 4., 3., 2.
        r = sp.hawkes(end, baseline=0., branching=0., initial_excess=z, decay=beta, seed=8)
        self.assertAlmostEqual(r.compensator, z/beta*(1-np.exp(-beta*end)))
        np.testing.assert_allclose(r.pre_intensity, z*np.exp(-beta*r.t))
        with self.assertRaises(ValueError):
            sp.hawkes(1., baseline=[.2], branching=[[-1.]], decay=beta)
