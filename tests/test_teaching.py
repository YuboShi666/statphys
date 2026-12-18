"""Check the component lessons against StatPhys and independent physical limits."""
from pathlib import Path
import runpy
import unittest

import numpy as np
from scipy.stats import skellam
import statphys as sp

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
basic = runpy.run_path(str(EXAMPLES / "basic.py"))
study = runpy.run_path(str(EXAMPLES / "xy_study.py"))
gallery = runpy.run_path(str(EXAMPLES / "gallery.py"))


class TeachingExamples(unittest.TestCase):
    def test_clock_and_thermal_limits(self):
        switch = basic["direct_path"]([[0, 2], [1, 0]], 10000., 1)
        np.testing.assert_allclose(switch.occupation(), [1/3, 2/3], atol=.02)
        absorbed = basic["direct_path"]([[0, 1], [0, 0]], 10., 7)
        self.assertEqual(absorbed.states.tolist(), [0, 1])
        self.assertAlmostEqual(absorbed.occupation().sum(), 1.)
        free = basic["free_paths"](50, .1, .75, 2048, 10)
        self.assertAlmostEqual(sp.msd(free)[-1]/20, .75, delta=.06)
        x = basic["embedded_bath"]()
        self.assertAlmostEqual(x.mean(), 0., delta=.1)
        self.assertAlmostEqual(x.var(), 1., delta=.12)

    def test_custom_steps(self):
        x = basic["geometric"]()
        r = sp.solve_sde(lambda x, t: .2*x, lambda x, t: .4*x, 1., dt=.005,
                         steps=400, paths=4096, stride=40, seed=8,
                         method="milstein", diffusion_dx=lambda x, t: .4)
        np.testing.assert_allclose(x, r.x[-1], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(basic["wave_frames"](), gallery["waves"](), atol=1e-12)
        np.testing.assert_allclose(basic["ou"](360, 3, .015, 1.5, 12), gallery["fluctuations"]())
        values, acceptance = basic["gaussian_chain"]()
        chain = sp.metropolis_hastings(lambda x: -.5*x*x, 0., samples=10000,
                                       burn_in=1000, scale=1.5, seed=23)
        np.testing.assert_array_equal(values, chain.samples)
        self.assertAlmostEqual(acceptance, chain.acceptance)

    def test_currents(self):
        for a in [1, 2]:
            current, sigma = basic["ring_rates"](a)
            self.assertAlmostEqual(current[0, 1], (a-1)/3)
            self.assertAlmostEqual(sigma, (a-1)*np.log(a))
        tail = basic["tilted_counts"]()
        self.assertLess(abs(tail.probability - skellam.sf(69, 40, 20)), 5*tail.sem)

    def test_xy_path_and_periodicity(self):
        for angle in (240, 360):
            m = sp.NonreciprocalXY((16, 16), vision_angle=angle)
            x = m.initial_state("random", seed=4)
            np.testing.assert_allclose(basic["cone_torque"](x, angle), m.torque(x), atol=1e-14)
            manual, values = basic["xy_steps"](m, x, .5, .005, 120, 40, 10, 22)
            names = ("magnetization", "vortex_density", "entropy_production")
            r = sp.Langevin(m, temperature=.5, dt=.005).run(
                120, initial=x, burn_in=40, stride=10, seed=22, observables=names)
            np.testing.assert_allclose(np.exp(1j*manual), np.exp(1j*r.final_angles), atol=1e-12)
            np.testing.assert_allclose(values, [r.moments[k].mean for k in names], atol=1e-11)
            if angle == 360:
                self.assertAlmostEqual(basic["cone_torque"](x, angle).sum(), 0.)

    def test_xy_window_pairing(self):
        a, b = (study["study"](replicas=2, workers=w) for w in (1, 2))
        self.assertEqual(len(a), 8)
        self.assertEqual(len({s for row in a for s in row.seeds}), 16)
        for left, right in zip(a, b):
            self.assertEqual(left.point, right.point)
            for k, x in left.samples.items():
                self.assertEqual(x.shape, (2, 2))
                np.testing.assert_array_equal(x, right.samples[k])
        # A common offset cancels in the paired differences.
        self.assertEqual(study["summary"](np.array([[1., 2.], [3., 4.]])), (3., 1., 1., 0.))

    def test_paper_observables(self):
        paper = runpy.run_path(str(EXAMPLES / "paper_applications.py"))
        np.testing.assert_allclose(basic["colloid_msd"](42), paper["colloid"](42), rtol=1e-12)
        self.assertAlmostEqual(basic["motor_fano"](4, 42), .75, delta=.08)
        # At infinite temperature only the seed flips.
        spins = np.ones((4, 4), int)
        basic["wolff"](spins, np.inf, np.random.default_rng(8))
        self.assertEqual((spins < 0).sum(), 1)

    def test_scans_and_spectra(self):
        def measure(d, *, seed):
            r = sp.brownian(100, dt=.01, diffusion=d, paths=256, stride=100, seed=seed)
            return {"D": sp.msd(r.x)[-1]/(2*r.t[-1])}

        grid = sp.replica_scan(measure, [.5, 1., 2.], replicas=12, workers=2, seed=24)
        np.testing.assert_allclose(list(basic["diffusion_scan"]()),
                                   [(r.point, r.mean["D"], r.sem["D"]) for r in grid])
        data = sp.ising_scan(8, [1.9, 2.1, 2.3, 2.5], algorithm="wolff", seed=7)
        np.testing.assert_allclose(list(basic["energy_points"]()),
                                   np.column_stack([data[k] for k in ("temperature", "energy", "energy_sem")]))
        x = sp.noise.generate("ou", samples=20000, rate=1., dt=.05, seed=90)[:, 0]
        ac, f, p, n = basic["analyze"](x, .05)
        ref = sp.TimeSeries(x, dt=.05)
        np.testing.assert_allclose(ac, ref.autocorrelation(max_lag=3))
        np.testing.assert_allclose((f, p), ref.power_spectrum(segment=512))
        self.assertAlmostEqual(n, ref.effective_sample_size())
