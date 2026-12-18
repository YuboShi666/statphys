import unittest

import numpy as np

import statphys as sp


class Jumps(unittest.TestCase):
    def setUp(self):
        self.r = np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0]])

    def test_ring(self):
        path = sp.gillespie(self.r, [1/3]*3, 20000, seed=439)
        np.testing.assert_allclose(path.occupation(), 1/3, atol=.012)
        self.assertEqual(path.counts().sum()+1, len(path.t))
        np.testing.assert_array_equal(path.at(path.t), path.states)
        self.assertAlmostEqual(sp.trajectory_entropy(path, self.r)/path.end,
                               np.log(2), delta=.04)
        self.assertFalse(sp.detailed_balance(self.r))
        self.assertTrue(sp.detailed_balance(self.r+self.r.T))
        # Forward and backward event counts are Poisson with rates 2 and 1.
        for bias in (-.2, 0., .43):
            value = sp.jump_scgf(self.r, self.r-self.r.T, bias)
            self.assertAlmostEqual(value, 2*np.expm1(bias)+np.expm1(-bias))

    def test_absorption(self):
        rates = [[0, 10], [0, 0]]
        p = sp.gillespie(rates, 0, 10, seed=12)
        self.assertEqual(p.at(10.), 1)
        self.assertAlmostEqual(p.occupation()[1], (10-p.t[1])/10)
        self.assertTrue(np.isinf(sp.trajectory_entropy(p, rates, initial=[1,0], final=[0,1])))
        np.testing.assert_allclose(sp.mean_first_passage(rates, 1), [.1, 0])
        np.testing.assert_allclose(sp.committor(self.r, 0, 2), [0, 2/3, 1])
        with self.assertRaises(ValueError):
            sp.mean_first_passage(rates, 0)
        with self.assertRaises(RuntimeError):
            sp.gillespie(self.r, 0, 100., max_events=3, seed=3)
        with self.assertRaises(ValueError):
            p.at(11.)

    def test_work_and_response(self):
        self.assertAlmostEqual(sp.jarzynski([-10000]*3, .1), -10000)
        self.assertAlmostEqual(sp.crooks_log_ratio(3., 3., .5), 0.)
        np.testing.assert_allclose(sp.step_response([4,3,1], 2), [0,.5,1.5])
        np.testing.assert_allclose(sp.green_kubo([4,3,1], .5), [0,1.75,2.75])


class Noise(unittest.TestCase):
    def test_rtn(self):
        x = sp.telegraph_noise(60000, dt=.25, rate=1., amplitude=2., seed=82)
        self.assertEqual(set(x.ravel()), {-2., 2.})
        self.assertAlmostEqual(np.mean(x[:-1]*x[1:])/4, np.exp(-.5), delta=.02)
        bath = sp.fluctuator_bath(40000, dt=.25, rates=[1, 5], amplitudes=[2, 1], seed=32)
        self.assertAlmostEqual(bath.var(), 5., delta=.15)

    def test_fractional_increments(self):
        for H in (.2, .5, .85):
            z = sp.fractional_brownian(12, hurst=H, dt=.2, paths=18000, seed=4).x
            y = np.diff(z, axis=0)/(.2**H)
            self.assertAlmostEqual(np.mean(y[1:]*y[:-1]), 2**(2*H-1)-1, delta=.02)
            self.assertAlmostEqual(np.var(z[-1])/(2.4**(2*H)), 1., delta=.04)

    def test_frequency_and_stable_scale(self):
        for n in (255, 256):
            x = sp.powerlaw_noise(n, dt=1., exponent=1., low=.1, high=.3,
                                  std=2., paths=200, seed=52)
            f = np.fft.rfftfreq(n)
            mask = (f < .1) | (f > .3)
            self.assertLess(np.max(abs(np.fft.rfft(x, axis=0)[mask])), 1e-10)
            self.assertAlmostEqual(x.std(), 2., delta=.05)
        f, psd = sp.noise_spectrum(np.sin(np.arange(512)*np.pi/4), 1.)
        self.assertEqual(f[np.argmax(psd)], .125)
        z = sp.levy_flight(1, alpha=1.4, dt=.7, paths=24000, seed=4).x[-1]
        self.assertAlmostEqual(np.cos(z).mean(), np.exp(-.7), delta=.02)

    def test_matrix_noise_and_scalar_srk(self):
        f = lambda t, x: np.zeros_like(x)
        g = np.array([[2., -1.], [1., 3.]])
        z = np.array([[1., .1], [-.5, .3]])
        for method in ("heun", "euler"):
            y = sp.solve_system(f, lambda t, x: g, [0,0], dt=.25, steps=2, method=method, noise=z)
            np.testing.assert_allclose(y.x[-1], .5*g @ z.sum(axis=0))
        y = sp.solve_system(f, lambda t, x: x[:,None], [1.], dt=.01, steps=1,
                            method="srk", noise=[[2.]])
        self.assertAlmostEqual(y.x[-1,0], 1+.2+.5*(.2**2-.01))
        with self.assertRaises(ValueError):
            sp.solve_system(f, lambda t, x: g, [0,0], dt=.25, steps=2, method="srk")


class Biology(unittest.TestCase):
    def test_fixation_laws(self):
        n = 40
        i = np.arange(n+1)
        for f in (1., 1.2):
            rates = sp.moran_rates(n, fitness=f)
            q = sp.committor(rates, 0, n)
            exact = i/n if f == 1. else (1.-f**(-i))/(1.-f**(-n))
            np.testing.assert_allclose(q, exact, atol=1.e-13)
        with self.assertRaises(ValueError):
            sp.birth_death_rates([1.,1.], [0.,1.])
