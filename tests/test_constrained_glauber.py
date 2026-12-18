"""Check the mirror constraint independently of the native local reduction."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import statphys as sp


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
basic = runpy.run_path(str(EXAMPLES / "basic.py"))
study = runpy.run_path(str(EXAMPLES / "constrained_glauber.py"))


class MirrorGlauber(unittest.TestCase):
    def test_cross_hamiltonian(self):
        rng = np.random.default_rng(74)
        for params in (dict(vision_angle=306), dict(vision_angle=120), dict(alpha=.7)):
            model = sp.NonreciprocalXY((4, 7), weights=(1., -.3, .7, 2.), **params)
            theta = model.initial_state("random", seed=rng)
            original = theta.copy()
            self.assertAlmostEqual(basic["embedded_energy"](model, theta, theta+np.pi), 0.)
            for site in np.ndindex(theta.shape):
                proposal = rng.uniform(-9, 9)
                de = basic["mirror_delta"](model, theta, site, proposal)
                self.assertAlmostEqual(sp.cone_delta_energy(model, theta, site, proposal), de)
                p = sp.cone_acceptance(model, theta, site, proposal, .65, rule="constrained")
                self.assertAlmostEqual(p, .5*(1-np.tanh(de/1.3)))
            np.testing.assert_array_equal(theta, original)

    def test_crossing_a_single_gate(self):
        # The outgoing right bond opens. The left neighbor still points at this site.
        model = sp.NonreciprocalXY((3, 5), vision_angle=120, weights=(1, 0, 0, 0))
        a = model.initial_state()
        a[0, -1] = np.pi/3+.02
        b = np.pi/3-.02
        change = np.cos(a[0, -1])-np.cos(b)
        def cost(rule):
            return sp.cone_delta_energy(model, a, (0, 4), b, rule=rule)
        self.assertAlmostEqual(cost("constrained"), .5*change)
        self.assertAlmostEqual(cost("averaged"), cost("constrained"))
        self.assertAlmostEqual(cost("selfish"), -np.cos(b))
        self.assertAlmostEqual(cost("joint"), -np.cos(b)+change)

    def test_reciprocal_limit(self):
        model = sp.XY((6, 5), coupling=1.7)
        x = model.initial_state("random", seed=21)
        y = x.copy()
        y[0, 0] = .27
        de = model.energy(y)-model.energy(x)
        for rule in ("constrained", "selfish", "joint"):
            actual = sp.cone_delta_energy(model, x, (0, 0), .27, rule=rule)
            self.assertAlmostEqual(actual, de*(2 if rule == "joint" else 1))

    def test_attempts_and_sweeps(self):
        model = sp.NonreciprocalXY((4, 7), vision_angle=306)
        for when, times in (("start", [3, 6, 9]), ("end", [6, 9, 12])):
            args = dict(seed=17, initial="random", sample_at=when)
            result = sp.constrained_glauber(model, .8, sweeps=9, burn_in=3, stride=3, **args)
            np.testing.assert_array_equal(result.t, times)
            for rule in ("averaged", "constrained"):
                ref = sp.cone_monte_carlo(model, .8, steps=9*28, burn_in=3*28, stride=3*28,
                                          diff_max=.1, rule=rule, **args)
                np.testing.assert_array_equal(ref.final_angles, result.final_angles)
                for k in ref.series:
                    np.testing.assert_array_equal(ref.series[k], result.series[k])

    def test_mirror_loop(self):
        args = (sp.NonreciprocalXY((4, 4), vision_angle=306), .7, 10, .9, 23)
        x, m = basic["glauber_loop"](*args)
        y, m2 = basic["glauber_loop"](*args, increment=sp.cone_delta_energy)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(m, m2)

    def test_small_proposals_recover_drift_and_diffusion(self):
        model = sp.NonreciprocalXY((4, 5), alpha=.6)
        x = model.initial_state("random", seed=42)
        # Conditional on selecting this site, integrate over a uniform proposal.
        site, temperature, delta = (1, 4), .72, .001
        z, weights = np.polynomial.legendre.leggauss(12)
        turns = delta*z
        probabilities = np.array([sp.cone_acceptance(model, x, site, x[site]+d, temperature,
                                                     rule="constrained") for d in turns])
        dt = delta**2/(12*temperature)
        self.assertAlmostEqual((weights*probabilities) @ turns/(2*dt),
                               model.torque(x)[site], delta=1e-5)
        self.assertAlmostEqual((weights*probabilities) @ (turns**2)/(4*dt),
                               temperature, delta=1e-5)

    def test_zero_coupling(self):
        model = sp.XY((120, 120), coupling=0)
        n, delta, sweeps = 120**2, 1., 9
        result = sp.constrained_glauber(model, .4, sweeps=sweeps, delta=delta, seed=10)
        # Each attempt selects a given site with probability 1/n and accepts with 1/2.
        exact = (1+(np.sin(delta)/delta-1)/(2*n))**(n*sweeps)
        self.assertAlmostEqual(np.cos(result.final_angles).mean(), exact, delta=.03)

    def test_invalid_inputs(self):
        for kwargs in (dict(sweeps=0), dict(burn_in=-1), dict(delta=0),
                       dict(stride=3), dict(temperature=0), dict(delta=np.nan),
                       dict(model=sp.NonreciprocalXY((3, 3), drive=(1., 0., 1.)))):
            with self.assertRaises(ValueError):
                sp.constrained_glauber(**(dict(model=sp.XY((3, 4)), temperature=.5,
                                               sweeps=4) | kwargs))

    def test_pool_and_replay(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            a = study["scan"](4, [37], 2, 1, out)
            b = study["scan"](4, [37], 2, 2, out)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 3)
            self.assertTrue(all(0 < row["m"] <= 1 and row["cv"] > 0 for row in a))
        group = sp.ReplicaSummary(("constrained", .5, 2), (1, 2), {
            "m": np.array([.2, .6]), "m_var": np.array([.01, .01]),
            "energy": np.array([-4., -2.]), "energy_var": np.array([1., 3.]),
            "drift": np.zeros(2)})
        row = study["summarize"](group)
        self.assertAlmostEqual(row["cv"], 3.)
        self.assertAlmostEqual(row["m_sd"], np.sqrt(.05))
        self.assertAlmostEqual(row["m_sem"], .2)

    def test_published_windows(self):
        import csv
        from itertools import groupby

        def read(name):
            path = EXAMPLES.parent / "docs" / "_data" / name
            with path.open(encoding="utf8") as f:
                return list(csv.DictReader(f))

        raw = read("glauber_replicas.csv")
        table = read("glauber.csv")
        paper = read("glauber_fig3.csv")
        self.assertEqual(len(paper), 48)
        self.assertEqual(len(table), 49)
        self.assertEqual(len(raw), 392)
        key = lambda r: (r["window"], r["method"], float(r["temperature"]), int(r["side"]))
        for row, (identity, records) in zip(table, groupby(raw, key), strict=True):
            self.assertEqual(key(row), identity)
            items = list(records)
            seeds = tuple(int(r["seed"]) for r in items)
            self.assertEqual(len(set(seeds)), 8)
            samples = {k: np.array([float(r[k]) for r in items])
                       for k in ("m", "m_var", "energy", "energy_var", "drift")}
            group = sp.ReplicaSummary(identity[1:], seeds, samples)
            for name, value in study["summarize"](group).items():
                if name != "method":
                    self.assertAlmostEqual(float(row[name]), value)
        for row, ref in zip(table[:-1], paper, strict=True):
            self.assertEqual((row["method"], row["temperature"]), (ref["method"], ref["temperature"]))
        self.assertEqual([r["seed"] for r in raw[16:24]], [r["seed"] for r in raw[-8:]])
