import unittest

import numpy as np
from scipy.sparse import csr_matrix

import statphys as sp


class Collective(unittest.TestCase):
    def test_spin_updates(self):
        def exact(t):
            return sp.canonical([-8,0,8], t, degeneracies=[2,12,2]).internal_energy

        x = np.ones((2,2))
        for name in ("glauber", "swendsen_wang"):
            r = sp.sample_ising(x, 3., samples=50000, seed=5, algorithm=name)
            self.assertAlmostEqual(r.energy.mean(), exact(3.), delta=.18)
            self.assertEqual(r.energy[-1], sp.ising_energy(r.final_spins))
        p = sp.parallel_tempering(x, [2.,3.,5.], samples=30000, seed=30)
        np.testing.assert_allclose(p.energy.mean(axis=1), [exact(t) for t in p.temperatures],
                                   atol=.18)
        self.assertTrue(((p.accepted > 0) & (p.accepted <= p.proposed)).all())
        s = sp.wang_landau(x, seed=4)
        self.assertTrue(s.converged)
        np.testing.assert_array_equal(s.energy, [-8,0,8])
        np.testing.assert_allclose(np.exp(s.log_density), [2,12,2], rtol=.2)
        limited = sp.wang_landau(x, seed=4, max_steps=20)
        self.assertFalse(limited.converged)
        x = np.random.default_rng(4).choice([-1,1], size=(7,8))
        r = sp.sample_ising(x, 2., samples=100, algorithm="kawasaki", seed=8)
        np.testing.assert_array_equal(r.magnetization, x.sum())
        self.assertEqual(r.energy[-1], sp.ising_energy(r.final_spins))

    def test_vector_spins(self):
        z = np.tile([1.,0.,0.], (60,60,1))
        x = sp.heisenberg(z, 1., sweeps=20, coupling=0., seed=123)
        np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1., atol=1e-12)
        np.testing.assert_allclose(x.mean(axis=(0,1)), 0., atol=.035)
        np.testing.assert_allclose((x*x).mean(axis=(0,1)), 1/3, atol=.025)
        r = sp.kinetic_ising([1,-1], [[0,0],[3,0]], .01, sweeps=50, field=[4,0], seed=2)
        np.testing.assert_array_equal(r.x[-1], [1,1])

    def test_directionality(self):
        j = np.array([[0.,2.],[0.,0.]])
        for coupling in (j, csr_matrix(j)):
            r = sp.kuramoto([0.,np.pi/2], 0., coupling=coupling, steps=1, dt=.1)
            np.testing.assert_allclose(r.x[-1], [.2,np.pi/2])
        r = sp.vicsek([[.05,1],[1.95,1]], [0.,np.pi/2], box=2., radius=.2,
                      dt=.1, steps=1, speed=1.)
        np.testing.assert_allclose(r.v[-1], np.sqrt(.5))

    def test_active_covariance(self):
        for kind in ("abp", "rtp", "aoup"):
            r = sp.active_particles(np.zeros((30000,2)), kind=kind, steps=3,
                                    dt=.2, speed=2, rate=1.2, seed=123)
            np.testing.assert_allclose(r.x[1], .2*r.v[0])
            corr = np.mean((r.v[0]*r.v[-1]).sum(axis=1))/4
            self.assertAlmostEqual(corr, np.exp(-1.2*.6), delta=.025)
