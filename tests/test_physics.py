import math
import unittest
from itertools import product

import numpy as np

from statphys import block_sem, canonical, ising_energy, sample_ising


class Thermodynamics(unittest.TestCase):
    def test_two_levels(self):
        result = canonical([0, 6], 3, k_b=2)
        p = 1 / (1 + math.e)
        self.assertAlmostEqual(result.internal_energy, 6*p)
        self.assertAlmostEqual(result.log_z, math.log1p(math.exp(-1)))
        self.assertAlmostEqual(result.free_energy, -6*result.log_z)
        self.assertAlmostEqual(result.entropy, 2*(result.log_z + p))
        self.assertAlmostEqual(result.heat_capacity, 2*p*(1-p))
        self.assertAlmostEqual(result.mean([1, -1]), 1-2*p)

    def test_degeneracy(self):
        a = canonical([0, 1], 1, degeneracies=[1, 3])
        b = canonical([0, 1, 1, 1], 1)
        self.assertAlmostEqual(a.entropy, b.entropy)
        self.assertAlmostEqual(a.probabilities[1], b.probabilities[1:].sum())

    def test_cold_limit(self):
        a = canonical([-10000, 10000], 0.01, degeneracies=[2, 1])
        self.assertEqual(a.free_energy, -10000 - 0.01*math.log(2))
        self.assertAlmostEqual(a.entropy, math.log(2))
        self.assertEqual(a.heat_capacity, 0)

    def test_offset(self):
        a = canonical([1e12, 1e12+1], 1)
        b = canonical([0, 1], 1)
        self.assertEqual(a.heat_capacity, b.heat_capacity)
        self.assertEqual(a.entropy, b.entropy)

    def test_invalid(self):
        for e, t, g in [([], 1, None), ([1], 0, None), ([np.nan], 1, None),
                        ([0], 1, [0]), ([0], 1, [1.5]), ([1], 1, [1, 2])]:
            with self.assertRaises(ValueError):
                canonical(e, t, degeneracies=g)


class Ising(unittest.TestCase):
    def test_bonds(self):
        self.assertEqual(ising_energy(np.ones((3, 4)), field=0.5), -30)
        self.assertEqual(ising_energy([[1,-1], [-1,1]]), 8)

    def test_seed_and_input(self):
        s = np.ones((3, 4))
        a, b = [sample_ising(s, 3, seed=4, samples=20, interval=2) for _ in range(2)]
        np.testing.assert_array_equal(a.energy, b.energy)
        self.assertEqual(len(a.energy), 20)
        self.assertEqual(a.energy[-1], ising_energy(a.final_spins))
        self.assertTrue((s == 1).all())

    def test_against_enumeration(self):
        states = np.array(list(product([-1, 1], repeat=4))).reshape(-1, 2, 2)
        params = dict(field=0.4, coupling=0.7)
        m = states.sum(axis=(1, 2))
        exact = canonical([ising_energy(s, **params) for s in states], 3)
        run = sample_ising(states[0], 3, samples=30000, seed=42, **params)
        self.assertAlmostEqual(run.energy.mean()/4, exact.internal_energy/4, delta=.05)
        self.assertAlmostEqual(run.magnetization.mean()/4, exact.mean(m)/4, delta=.05)
        self.assertAlmostEqual(run.heat_capacity_per_spin, exact.heat_capacity/4, delta=.04)
        chi = (exact.mean(m*m) - exact.mean(m)**2) / 12
        self.assertAlmostEqual(run.susceptibility_per_spin, chi, delta=.05)

    def test_blocks(self):
        self.assertAlmostEqual(block_sem([1, 1, 3, 3], 2), 1)
        with self.assertRaises(ValueError):
            block_sem([1, 2, 3], 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            ising_energy([[0, 1], [1, 1]])
        with self.assertRaises(ValueError):
            sample_ising(np.ones((2, 2)), 1, interval=0)
