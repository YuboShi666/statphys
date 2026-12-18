"""Replica-level uncertainty, streamed observation windows and XY controls."""
import unittest

import numpy as np

import statphys as sp


class ReplicaScan(unittest.TestCase):
    @staticmethod
    def simulate(aperture, *, seed):
        solver = sp.Langevin(sp.NonreciprocalXY((5, 7), vision_angle=aperture),
                             temperature=.5, dt=.01)
        run = solver.run(60, burn_in=7, stride=3, initial="random", seed=seed,
                         block_samples=5, chunk_size=8, store=False)
        return {"m": run.moments["magnetization"].mean,
                "vortices": run.block_means["vortex_density"]}

    def test_parallel_replay(self):
        angles = [360, 240, 240]
        serial = sp.replica_scan(self.simulate, angles, replicas=4, seed=21)
        threaded = sp.replica_scan(self.simulate, angles, replicas=4, workers=3, seed=21)
        self.assertEqual([result.point for result in serial], angles)
        seeds = [s for result in serial for s in result.seeds]
        self.assertEqual(len(set(seeds)), 12)
        self.assertEqual(seeds, sp.parameter_scan(lambda _, seed: seed, range(12), seed=21))
        for a, b in zip(serial, threaded):
            self.assertEqual(a.seeds, b.seeds)
            self.assertEqual(a.samples["m"].shape, (4,))
            self.assertEqual(a.samples["vortices"].shape, (4, 4))
            for key in a.samples:
                np.testing.assert_array_equal(a.samples[key], b.samples[key])
            for i, seed in enumerate(a.seeds):
                repeated = self.simulate(a.point, seed=seed)
                for key, value in repeated.items():
                    np.testing.assert_array_equal(a.samples[key][i], value)

    def test_between_replica_uncertainty(self):
        # Perfectly correlated windows within one run cannot increase the sample size.
        values = iter([1., 2., 3.])

        def point(_, *, seed):
            x = next(values)
            return {"blocks": [x, x], "scalar": x}

        r, = sp.replica_scan(point, [None], replicas=3, seed=18)
        for key in r.samples:
            np.testing.assert_allclose(r.mean[key], 2.)
            np.testing.assert_allclose(r.sem[key], 1/np.sqrt(3))

    def test_validation(self):
        for data in (({}, {}), ({"x": 1}, {"y": 1}), ({"x": 1}, {"x": [1, 2]}),
                     ({"x": 1j}, {}), ({"x": np.inf}, {}), ({"x": []}, {})):
            results = iter(data)
            with self.assertRaises(ValueError):
                sp.replica_scan(lambda x, seed: next(results), [1], replicas=2, seed=7)
        with self.assertRaises(ValueError):
            sp.replica_scan(self.simulate, [240], replicas=1)
        with self.assertRaises(ValueError):
            sp.replica_scan(self.simulate, [], replicas=3)


class WindowStatistics(unittest.TestCase):
    def test_windows_and_noise_chunks(self):
        model = sp.NonreciprocalXY((4, 7), vision_angle=240)
        for backend in ("cpu", "numpy"):
            solver = sp.Langevin(model, dt=.01, temperature=.5, backend=backend)
            for sample_at in ("start", "end"):
                obs = ["magnetization", "vortex_density"]
                if sample_at == "end":
                    obs.append("entropy_production")
                kwargs = dict(steps=72, burn_in=11, stride=3, initial="random", seed=2,
                              observables=obs, sample_at=sample_at)
                full = solver.run(**kwargs)
                self.assertEqual(full.block_means, {})
                for chunk, width in ((1, 6), (7, 1), (11, 24), (13, 3), (50, 4), (80, 8)):
                    summary = solver.run(**kwargs, chunk_size=chunk, block_samples=width, store=False)
                    self.assertIsNone(summary.t)
                    self.assertEqual(summary.series, {})
                    np.testing.assert_allclose(summary.final_angles, full.final_angles)
                    for key in obs:
                        expected = full.series[key].reshape(-1, width).mean(axis=1)
                        np.testing.assert_allclose(summary.block_means[key], expected, atol=1e-12)
                        self.assertAlmostEqual(summary.moments[key].mean, expected.mean())
                        self.assertEqual(summary.moments[key].count, 24)
        for invalid in (0, -1, 5, 25, True):
            with self.assertRaises(ValueError):
                solver.run(72, stride=3, block_samples=invalid)

    def test_zero_torque_limits(self):
        for aperture in (240, 360):
            model = sp.NonreciprocalXY((3, 5), vision_angle=aperture)
            aligned = sp.Langevin(model, dt=.01, temperature=0).run(
                30, initial="ordered", block_samples=10, store=False)
            for key, expected in (("magnetization", 1.), ("correlation", 1.),
                                  ("vortex_density", 0.)):
                np.testing.assert_array_equal(aligned.block_means[key], expected)
            free = sp.NonreciprocalXY((5, 4), vision_angle=aperture, coupling=0.)
            solver = sp.Langevin(free, dt=.3, temperature=2.)
            z = np.random.default_rng(55).normal(size=(50, 5, 4))
            output = solver.run(50, initial="ordered", noise=z, chunk_size=7, stride=5,
                                block_samples=2, observables="entropy_production", store=False)
            np.testing.assert_array_equal(output.block_means["entropy_production"], 0.)
            expected = (np.sqrt(1.2)*z.sum(axis=0)) % (2*np.pi)
            np.testing.assert_allclose(output.final_angles, expected, atol=1e-12)

    def test_periodic_seam_and_distinct_bonds(self):
        # On length-two axes east/west or north/south refer to the same neighbor.
        for shape in ((2, 2), (2, 7), (9, 2), (5, 6), (7, 17)):
            for angle in (90, 240, 360):
                m = sp.NonreciprocalXY(shape, vision_angle=angle, weights=(.4, 2., -.9, 1.1))
                kwargs = dict(steps=30, seed=82, stride=5, block_samples=3, chunk_size=8,
                              observables=["magnetization", "vortex_density", "entropy_production"])
                a, b = [sp.Langevin(m, temperature=.5, dt=.005, backend=backend).run(**kwargs)
                        for backend in ("cpu", "numpy")]
                np.testing.assert_allclose(a.final_angles, b.final_angles, atol=1.e-12)
                for key in a.series:
                    np.testing.assert_allclose(a.series[key], b.series[key], atol=1.e-11)

    def test_large_rectangular_lattice(self):
        # Cross the native parallel threshold and include a partial last SIMD group.
        x = np.random.default_rng(93).uniform(0., 2*np.pi, size=(181, 183))
        for aperture in (240, 360):
            m = sp.NonreciprocalXY(x.shape, vision_angle=aperture)
            args = dict(steps=6, initial=x, seed=584, stride=2, chunk_size=3,
                        block_samples=3, observables=["magnetization", "entropy_production"])
            a, b = [sp.Langevin(m, temperature=.5, dt=.005, backend=backend).run(**args)
                    for backend in ("cpu", "numpy")]
            np.testing.assert_allclose(a.final_angles, b.final_angles, atol=1.e-12)
            for key in a.block_means:
                np.testing.assert_allclose(a.block_means[key], b.block_means[key], atol=1.e-11)
