import unittest
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import statphys as sp


class Ensembles(unittest.TestCase):
    def test_shell(self):
        m = sp.microcanonical([0, 1, 2, 3], 1.5, width=1, degeneracies=[1, 2, 4, 1], k_b=2)
        self.assertEqual(m.multiplicity, 6)
        self.assertAlmostEqual(m.entropy, 2*np.log(6))
        assert_allclose(m.probabilities, [0, 1/3, 2/3, 0])
        self.assertAlmostEqual(m.internal_energy, 5/3)

    def test_grand(self):
        g = sp.grand_canonical([0, 3], [0, 1], 2, mu=1.)
        f = sp.fermi_dirac(3, 2, mu=1.)
        self.assertAlmostEqual(g.mean_particles, f)
        self.assertAlmostEqual(g.particle_variance, f*(1-f))
        self.assertAlmostEqual(g.log_xi, np.log1p(np.exp(-1)))
        self.assertAlmostEqual(g.grand_potential, g.internal_energy-2*g.entropy-f)

    def test_quantum_limits(self):
        assert_allclose(sp.fermi_dirac([-1e5, 0, 1e5], 1), [1, .5, 0])
        self.assertAlmostEqual(sp.bose_einstein(1e-12, 1)*1e-12, 1.)
        self.assertEqual(sp.bose_einstein(1e5, 1), 0)
        for fn in [sp.fermi_dirac, sp.bose_einstein]:
            self.assertAlmostEqual(fn(30, 1)/sp.maxwell_boltzmann(30, 1), 1.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sp.microcanonical([0], 1)
        with self.assertRaises(ValueError):
            sp.grand_canonical([0], [-1], 1, 0)
        with self.assertRaises(ValueError):
            sp.bose_einstein([1], 1, mu=1)


class Motion(unittest.TestCase):
    def test_walk(self):
        walk = sp.random_walk(30, dimensions=3, paths=20, seed=7)
        assert_array_equal(abs(np.diff(walk.x, axis=0)).sum(axis=2), 1.)
        for d in [1, 2, 3]:
            x = sp.random_walk(100, dimensions=d, paths=10000, stride=100, seed=9).x
            self.assertAlmostEqual(sp.msd(x)[-1], 100, delta=5)

    def test_brownian(self):
        r = sp.brownian(100, dimensions=3, paths=8000, diffusion=.5, dt=.01,
                        stride=20, workers=2, seed=7)
        assert_allclose(sp.msd(r.x), 3*r.t, rtol=.05)
        assert_allclose(np.cov(r.x[-1].T), np.eye(3), atol=.05)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sp.random_walk(5, stride=2)
        with self.assertRaises(ValueError):
            sp.brownian(2, dt=1., diffusion=-1.)


class Kinetics(unittest.TestCase):
    def test_two_states(self):
        rates = [[0, 2], [3, 0]]
        assert_allclose(sp.stationary(rates), [.6, .4])
        for t in (np.linspace(0, 3, 101), np.array([.01, .1, .1, 1.2])):
            p = sp.master_equation(rates, [1, 0], t)
            assert_allclose(p[:, 0], .6 + .4*np.exp(-5*t))
            assert_allclose(p.sum(axis=1), 1)
        self.assertAlmostEqual(sp.entropy_production(rates, [.6, .4]), 0.)

    def test_transient_feeder(self):
        r = [[0, 2, 0], [0, 0, 3], [0, 1, 0]]
        p = sp.stationary(r)
        assert_allclose(p, [0, .25, .75])
        self.assertAlmostEqual(sp.entropy_production(r, p), 0.)
        assert_allclose(sp.stationary([[0, 1e-20], [1, 0]]), [1, 1e-20])

    def test_driven_ring(self):
        r = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
        p = sp.stationary(r)
        current = sp.currents(r, p)
        assert_allclose(current, -current.T)
        assert_allclose(current.sum(axis=1), 0., atol=1e-12)
        self.assertAlmostEqual(sp.entropy_production(r, p), np.log(2))

    def test_absorbing(self):
        rates = [[0, 1], [0, 0]]
        self.assertEqual(sp.entropy_production(rates, [.5, .5]), np.inf)
        self.assertEqual(sp.entropy_production(rates, [0, 1]), 0.)
        assert_allclose(sp.stationary(rates), [0, 1], atol=1e-14)

    def test_validation(self):
        with self.assertRaises(ValueError):
            sp.stationary(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            sp.rate_matrix([[1]])
        with self.assertRaises(ValueError):
            sp.master_equation([[0]], [1], [2, 1])


class Criticality(unittest.TestCase):
    def test_wolff_exact(self):
        states = np.array(list(product([-1, 1], repeat=4))).reshape(-1, 2, 2)
        exact = sp.canonical([sp.ising_energy(s) for s in states], 3)
        a = sp.sample_ising(states[0], 3, algorithm="wolff", samples=60000, seed=8)
        self.assertAlmostEqual(a.energy.mean(), exact.internal_energy, delta=.09)
        self.assertAlmostEqual(a.heat_capacity_per_spin, exact.heat_capacity/4, delta=.02)
        self.assertEqual(a.energy[-1], sp.ising_energy(a.final_spins))
        self.assertEqual(a.magnetization[-1], a.final_spins.sum())

    def test_rectangular(self):
        s = np.ones((5, 8))
        r = sp.sample_ising(s, 3, coupling=.7, algorithm="wolff", interval=3, seed=7)
        self.assertEqual(r.energy[-1], sp.ising_energy(r.final_spins, coupling=.7))
        self.assertEqual(r.magnetization[-1], r.final_spins.sum())
        assert_array_equal(s, 1)
        with self.assertRaises(ValueError):
            sp.sample_ising(s, 3, field=.1, algorithm="wolff")

    def test_fft(self):
        x = np.array([.1, .5, .9, .3, .2])
        y = x-x.mean()
        direct = [np.mean(y[i:]*y[:len(y)-i]) for i in range(len(y))]
        assert_allclose(sp.autocorrelation(x, normalized=False), direct, atol=1e-14)
        assert_allclose(sp.spatial_correlation(x),
                        [np.mean(y*np.roll(y, i)) for i in range(len(y))])
        self.assertAlmostEqual(sp.binder_cumulant([-1, 1]), 2/3)

    def test_intersections(self):
        assert_allclose(sp.crossings([0, 1, 2, 3], [1, -1, 0, 1], [0]*4), [.5, 2.])

    def test_scan(self):
        args = dict(samples=200, block_size=20, seed=7, algorithm="wolff")
        a = sp.ising_scan(6, [2, 3], workers=2, **args)
        b = sp.ising_scan(6, [2, 3], workers=1, **args)
        assert_array_equal(a, b)
        self.assertTrue(a["abs_m"][0] > a["abs_m"][1])

    def test_plot(self):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("plot extra not installed")
        a = sp.ising_scan(4, [1, 3], seed=1, algorithm="wolff")
        ax = sp.plot_scan(a, "energy", error="energy_sem")
        assert_allclose(ax.lines[0].get_ydata(), a["energy"])
        plt.close(ax.figure)
