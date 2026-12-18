"""Consistency checks for the archived paper comparisons."""
from collections import defaultdict
import csv
from math import expm1, log1p, sqrt
from runpy import run_path
from pathlib import Path
from statistics import mean, stdev
import unittest


DATA = Path(__file__).resolve().parents[1] / "docs" / "_data"


def rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


class ApplicationResults(unittest.TestCase):
    def test_critical_torus_against_enumeration(self):
        import numpy as np
        theory = run_path(str(DATA.parents[1] / "examples/paper_applications.py"))["critical_bond"]
        beta = log1p(sqrt(2))/2
        for side in (2, 3, 4):
            n = side**2
            spins = 2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
            spin = spins.reshape(-1, side, side)
            bonds = sum((spin*np.roll(spin, 1, axis=i)).sum(axis=(1, 2)) for i in (1, 2))
            exact = np.average(bonds, weights=np.exp(beta*bonds))/(2*n)
            self.assertAlmostEqual(theory(side), exact, places=13)
        self.assertAlmostEqual(theory(4096), 1/sqrt(2), delta=.0001)

    def test_replica_statistics_and_targets(self):
        groups = defaultdict(list)
        for r in rows("replicas.csv"):
            groups[r["study"], r["parameter"]].append(r)
        comparisons = list(rows("comparison.csv"))
        self.assertEqual(len(comparisons), 21)
        self.assertEqual({s for s, _ in groups}, {"howse", "wolff", "barato", "baoab", "ring"})
        for r in comparisons:
            key = r["study"]
            batches = groups.pop((key, r["parameter"]))
            self.assertEqual(len(batches), 16)
            self.assertEqual(len({b["seed"] for b in batches}), 16)
            values = [float(b["value"]) for b in batches]
            x, ref, sem = map(float, (r["statphys"], r["reference"], r["sem"]))
            self.assertAlmostEqual(mean(values), x)
            self.assertAlmostEqual(stdev(values)/4, sem)
            self.assertAlmostEqual(x-ref, float(r["difference"]))
            self.assertGreater(sem, 0.)
            self.assertTrue((DATA / (key+".png")).is_file())
            if key == "howse":
                t = float(r["parameter"])
                self.assertAlmostEqual(ref, 4*.31*t + .5*(3.1*3.9)**2*(2*t/3.9+expm1(-2*t/3.9)))
                self.assertLess(abs(x-ref), 4*sem)
            elif key == "wolff":
                theory = run_path(str(DATA.parents[1] / "examples/paper_applications.py"))["critical_bond"]
                self.assertAlmostEqual(ref, theory(int(r["parameter"])))
                self.assertLess(abs(x-ref), 4*sem)
            else:
                target = {"barato": 3/float(r["parameter"]), "baoab": 1.,
                          "ring": 1/sqrt(5)}[key]
                self.assertAlmostEqual(ref, target)
                self.assertLess(abs(x-ref), 4*sem)
        self.assertFalse(groups)
