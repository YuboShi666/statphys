"""State-dependent event channels and generic Monte Carlo."""
import unittest

import numpy as np

import statphys as sp


class Channels(unittest.TestCase):
    def test_absorbing_and_replay(self):
        def run():
            return sp.jump_process([3, 0], [[-1, 1], [0, 1]],
                                   lambda x: [int(x[0]), 0.], 50., seed=91)
        path = run()
        np.testing.assert_array_equal(path.x.sum(axis=1), 3)
        np.testing.assert_array_equal(path.channels, [0,0,0])
        np.testing.assert_array_equal(path.x, path.at(path.t))
        np.testing.assert_array_equal(path.at(50.), [0,3])
        np.testing.assert_array_equal(path.t, run().t)
        self.assertAlmostEqual(path.time_average().sum(), 3.)
        with self.assertRaises(ValueError):
            path.at(-.1)

    def test_known_occupation_and_invalid_rates(self):
        # Constant input and an independent departure clock per occupant.
        path = sp.jump.jump_process([0], [[1],[-1]], lambda x: [2, x[0]], 3000., seed=46)
        self.assertAlmostEqual(path.time_average()[0], 2., delta=.13)
        for invalid in ([1.,-1.], [2.], [np.inf,0.]):
            with self.assertRaises(ValueError):
                sp.jump_process([0], [[1],[-1]], lambda x: invalid, 1.)
        with self.assertRaises(RuntimeError):
            sp.jump_process([0], [[1]], lambda x: [50.], 10., max_events=1, seed=3)
        with self.assertRaises(OverflowError):
            sp.jump_process([np.iinfo(np.int64).max], [[1]], lambda x: [100.], 1., seed=4)


class Sampling(unittest.TestCase):
    def test_gaussian_target(self):
        result = sp.metropolis_hastings(lambda x: -.5*x@x, [0.,0.], scale=1.5,
                                        samples=12000, burn_in=200, stride=2, seed=32)
        self.assertEqual(result.samples.shape, (12000,2))
        np.testing.assert_allclose(result.samples.mean(axis=0), 0., atol=.07)
        np.testing.assert_allclose(np.cov(result.samples.T), np.eye(2), atol=.10)
        self.assertTrue(.25 < result.acceptance < .65)
        np.testing.assert_allclose(result.log_density, -.5*(result.samples**2).sum(axis=1))

    def test_asymmetric_independence_proposal(self):
        # With q equal to the target, the Hastings ratio must be unity.
        def logp(x):
            return -x if x >= 0 else -np.inf

        result = sp.metropolis_hastings(logp, 0., proposal=lambda rng, x: rng.exponential(),
                                        log_proposal=lambda y, x: logp(y), samples=1000, seed=32)
        self.assertEqual(result.acceptance, 1.)
        self.assertAlmostEqual(result.samples.mean(), 1., delta=.1)
        with self.assertRaises(ValueError):
            sp.metropolis_hastings(logp, -1., samples=2)
        with self.assertRaises(ValueError):
            sp.metropolis_hastings(logp, 1., samples=1, proposal=lambda rng, x: [2,3])
