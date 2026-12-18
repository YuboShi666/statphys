"""Offline checks for documentation, public APIs and classical examples."""
from pathlib import Path
import runpy
import unittest

import numpy as np

import statphys as sp

ROOT = Path(__file__).resolve().parents[1]
atlas = runpy.run_path(str(ROOT / "tools/atlas.py"))
noise = runpy.run_path(str(ROOT / "examples/classical_noise.py"))


class Catalog(unittest.TestCase):
    def test_entries(self):
        rows = atlas["read_catalog"]()
        seen = set()
        refs = {}
        for r in rows:
            self.assertNotIn(r["method"], seen)
            seen.add(r["method"])
            self.assertIn(r["status"], ("Literature", "Example", "API"))
            self.assertRegex(r["doi"], r"^10\.\d{4,9}/\S+$")
            self.assertTrue(all(r[k] for k in r if k != "entry"))
            self.assertEqual(refs.setdefault(r["doi"], r["source"]), r["source"])
            if r["status"] == "API":
                self.assertTrue(r["entry"])
                for name in r["entry"].split():
                    self.assertIn(name, sp.__all__)
                    self.assertTrue(callable(getattr(sp, name)))
            elif r["status"] == "Example":
                self.assertTrue((ROOT / r["entry"]).is_file())
            else:
                self.assertFalse(r["entry"])

    def test_generated_markdown(self):
        for path, content in atlas["pages"](atlas["read_catalog"]()):
            self.assertEqual(path.read_text(encoding="utf-8"), content)


class ClassicalNoise(unittest.TestCase):
    def test_characteristic_functions(self):
        t = np.array([0., .01, .5, 1., 2.])
        for amplitude in (.6, 1., 3.):
            rt, ou = noise["paired_noise"](t, amplitude, 1.)
            w = np.sqrt(complex(1-amplitude**2))
            exact = np.exp(-t)*(np.cosh(w*t) + (np.sinh(w*t)/w if w else t))
            np.testing.assert_allclose(rt, exact.real, atol=1e-12)
            np.testing.assert_allclose(ou, np.exp(-amplitude**2*(2*t-1+np.exp(-2*t))/4))
        self.assertLess(rt[3], 0)
        self.assertGreater(ou[3], 0)

    def test_count_tilt(self):
        r = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
        z = noise["edge_characteristic"]
        self.assertAlmostEqual(z(r, 3., 0.), 1.)
        self.assertAlmostEqual(z(r, 3., 1.e-5).imag/1.e-5, 1.)
        self.assertAlmostEqual(z(r, 3., .4), z(r, 3., -.4).conjugate())


class Strategy(unittest.TestCase):
    def test_allocation(self):
        from collections import Counter

        rows = atlas["read_catalog"]()
        self.assertEqual(Counter(r["strategy"] for r in rows),
                         {"Core": 124, "External": 45, "Theory": 19})
        self.assertEqual(len(set(r["doi"] for r in rows)), 176)
