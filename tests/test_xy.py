"""Independent checks for lattice geometry, increments, MC and statistics."""
import unittest

import numpy as np
from scipy.special import expit

import statphys as sp


def explicit(model, x, time):
    """Slow four-neighbor loop, intentionally independent of roll and native code."""
    rows, cols = x.shape
    ax, ay, omega = model.drive
    f = np.zeros_like(x)
    energy = 0.
    for i, j in np.ndindex(x.shape):
        theta = x[i, j]
        for d, (di, dj, shift) in enumerate(((0,1,ax), (-1,0,ay), (0,-1,-ax), (1,0,-ay))):
            delta = x[(i+di) % rows, (j+dj) % cols]-theta
            p = np.cos(d*np.pi/2-theta)
            if model.alpha is None:
                gate = model.vision_angle == 360 or p > np.cos(np.deg2rad(model.vision_angle/2))
            else:
                gate = np.exp(model.alpha*p)
            weight = model.coupling*model.weights[d]*gate
            energy -= weight*np.cos(delta)
            f[i, j] += weight*np.sin(delta + shift*np.sin(omega*time))
    return f, energy


class VisionCone(unittest.TestCase):
    def setUp(self):
        self.shape = (5, 7)
        rng = np.random.default_rng(843)
        self.x = rng.uniform(0., 2*np.pi, self.shape)
        self.z = rng.normal(size=(23, *self.shape))

    def test_directions_and_boundary_ties(self):
        # The only visible neighbor is on the next row, never the next column.
        x = np.full(self.shape, 1.5*np.pi)
        x[1] = 0.
        m = sp.NonreciprocalXY(self.shape, vision_angle=90)
        np.testing.assert_allclose(m.torque(x)[0], 1.)
        self.assertAlmostEqual(m.directed_energy(x), -28.)
        for k in range(4):
            x = np.full(self.shape, k*np.pi/2)
            m = sp.NonreciprocalXY(self.shape, vision_angle=180)
            self.assertAlmostEqual(m.directed_energy(x), -35.)
            y = sp.Langevin(m, temperature=0, dt=.01).run(
                1, initial=x, observables="directed_energy")
            self.assertAlmostEqual(y.series["directed_energy"][0], -35.)

    def test_four_models_both_schemes(self):
        for opts in ({}, dict(alpha=1.5), dict(vision_angle=315, drive=(2.4,.1,20*np.pi)),
                     dict(vision_angle=360, weights=(1.,10.,-.9,10.))):
            model = sp.NonreciprocalXY(self.shape, **opts)
            for method in ("euler", "heun"):
                dt = .015
                x = self.x.copy()
                energies = []
                for i, z in enumerate(self.z):
                    f, e = explicit(model, x, i*dt)
                    if i >= 3 and (i-3) % 5 == 0:
                        energies.append(e)
                    dx = np.sqrt(dt)*z
                    if method == "heun":
                        f = .5*(f+explicit(model, x+dt*f+dx, (i+1)*dt)[0])
                    x = (x+dt*f+dx) % (2*np.pi)
                for backend in ("cpu", "numpy"):
                    run = sp.Langevin(model, temperature=.5, dt=dt, method=method,
                                      backend=backend).run(
                        20, burn_in=3, initial=self.x, stride=5, sample_at="start",
                        noise=self.z, chunk_size=4, observables="directed_energy")
                    np.testing.assert_allclose(run.t, dt*np.arange(3, 23, 5))
                    np.testing.assert_allclose(run.final_angles, x, atol=2e-12, rtol=0)
                    np.testing.assert_allclose(run.series["directed_energy"], energies, atol=2e-11)

    def test_reciprocal_gradient_and_vortices(self):
        model = sp.XY(self.shape, coupling=1.3)
        eps = np.zeros(self.shape)
        eps[0, -1] = 1e-5
        force = (model.energy(self.x-eps)-model.energy(self.x+eps))/2e-5
        self.assertAlmostEqual(force, model.torque(self.x)[0, -1])
        self.assertAlmostEqual(model.energy(np.zeros(self.shape)), -2*1.3*self.x.size)
        self.assertEqual(sp.vortex_charge(self.x).sum(), 0)
        self.assertEqual(sp.vortex_charge([[1.5*np.pi, np.pi], [0, np.pi/2]])[1, 0], 1)
        self.assertTrue(np.isfinite(model.initial_state("vortex")).all())

    def test_acceptance(self):
        for alpha in (None, .9):
            model = sp.NonreciprocalXY(self.shape, alpha=alpha, weights=(1,2,-.5,4))
            y = self.x.copy()
            y[0, -1] = 4.1
            de = model.directed_energy(y)-model.directed_energy(self.x)
            p = sp.cone_acceptance(model, self.x, (0,6), 4.1, .8, rule="joint")
            self.assertAlmostEqual(p, expit(-de/.8))
            for rule in ("averaged", "selfish", "joint"):
                forward = sp.cone_acceptance(model, self.x, (0,6), 4.1, .8, rule=rule)
                reverse = sp.cone_acceptance(model, y, (0,6), self.x[0,-1], .8, rule=rule)
                self.assertAlmostEqual(forward+reverse, 1.)
                r = sp.cone_monte_carlo(model, .8, steps=120, burn_in=12,
                                         stride=30, rule=rule, initial=self.x, seed=2)
                self.assertAlmostEqual(r.series["directed_energy"][-1],
                                       model.directed_energy(r.final_angles))
                self.assertAlmostEqual(r.t[-1], 132/self.x.size)

    def test_online_and_entropy(self):
        model = sp.NonreciprocalXY(self.shape, vision_angle=240)
        names = ("magnetization", "correlation", "entropy_production", "vortex_density",
                 "directed_energy", "column_x", "column_y")
        def simulate(backend, size, store=True):
            return sp.Langevin(model, temperature=.8, gamma=2, dt=.02, backend=backend).run(
                60, burn_in=4, stride=10, seed=993, observables=names,
                chunk_size=size, store=store)
        a, b, c = simulate("cpu", 13), simulate("numpy", 7), simulate("cpu", 2, False)
        np.testing.assert_array_equal(a.final_angles, c.final_angles)
        self.assertIsNone(c.t)
        self.assertFalse(c.series)
        for key in names:
            np.testing.assert_allclose(a.series[key], b.series[key], atol=1e-11)
            self.assertAlmostEqual(c.moments[key].mean, a.series[key].mean())
            self.assertAlmostEqual(c.moments[key].variance, a.series[key].var())
        # Compare a lifted one-step increment to its actual Gaussian log ratio.
        dt, kt = .25, .8
        f = model.torque(self.x)
        dx = dt*f+np.sqrt(2*kt*dt)*self.z[0]
        g = model.torque(self.x+dx)
        ratio = ((dx+dt*g)**2-(dx-dt*f)**2)/(4*kt*dt)
        r = sp.Langevin(model, temperature=kt, dt=dt).run(
            1, initial=self.x, noise=self.z[:1], observables="entropy_production")
        self.assertAlmostEqual(r.series["entropy_production"][0], ratio.mean()/dt)

    def test_invalid_estimators(self):
        for opts in (dict(method="heun"), dict(temperature=0)):
            solver = sp.Langevin(sp.XY(self.shape), dt=.01, **{"temperature": 1., **opts})
            with self.assertRaises(ValueError):
                solver.run(5, observables="entropy_production")
        model = sp.NonreciprocalXY(self.shape, drive=(1., 0., 1.))
        with self.assertRaises(ValueError):
            sp.cone_monte_carlo(model, 1., steps=10)
        with self.assertRaises(ValueError):
            sp.Langevin(model, temperature=.8, dt=.1).run(1, observables="entropy_production")

    def test_convergence_for_smooth_torque(self):
        from scipy.integrate import solve_ivp

        model = sp.NonreciprocalXY((4,5), alpha=.8)
        x = model.initial_state("random", seed=7)

        def f(t, a):
            return model.torque(a.reshape(x.shape)).ravel()

        exact = solve_ivp(f, (0., .3), x.ravel(), method="DOP853",
                          atol=1e-13, rtol=1e-13).y[:, -1]
        for method, order in (("euler", 1), ("heun", 2)):
            errors = []
            for n in (20, 40, 80):
                y = sp.Langevin(model, temperature=0, dt=.3/n, method=method).run(
                    n, initial=x, stride=n)
                err = np.angle(np.exp(1j*(exact-y.final_angles.ravel())))
                errors.append(np.linalg.norm(err))
            np.testing.assert_allclose(-np.diff(np.log2(errors)), order, atol=.05)

    def test_heun_recomputes_visibility_on_predictor(self):
        model = sp.NonreciprocalXY((3,3), vision_angle=90.)
        x = np.zeros((3,3))
        x[1,1] = np.pi/4-.01
        x[0,1] = np.pi/2
        z = np.zeros((1,3,3))
        z[0,1,1] = .4
        dt = .01
        f, _ = explicit(model, x, 0.)
        delta = np.sqrt(dt)*z[0]
        pred = x + dt*f + delta
        g, _ = explicit(model, pred, dt)
        self.assertLess(f[1,1], 0.)
        self.assertGreater(g[1,1], 0.)
        y = sp.Langevin(model, temperature=.5, dt=dt, method="heun").run(1, initial=x, noise=z)
        np.testing.assert_allclose(y.final_angles, (x+.5*dt*(f+g)+delta) % (2*np.pi),
                                   atol=1e-12)

    def test_spectra_and_visible_bonds(self):
        factor = sp.structure_factor(self.x)
        self.assertAlmostEqual(factor.sum(), self.x.size)
        m = abs(np.exp(1j*self.x).mean())
        self.assertAlmostEqual(factor[0,0], self.x.size*m**2)
        c = sp.spin_correlation(self.x)
        self.assertAlmostEqual(c[0,0], 1.)
        self.assertAlmostEqual(c[0,1], np.cos(self.x-np.roll(self.x, 1, 1)).mean())
        np.testing.assert_allclose(sp.spin_correlation(self.x, connected=True), c-m*m)
        x = np.zeros(self.shape)
        model = sp.NonreciprocalXY(self.shape, vision_angle=90)
        np.testing.assert_equal(model.bonds(x)[0,0], [1.,0.,0.,0.])
        with self.assertRaises(ValueError):
            sp.NonreciprocalXY(self.shape, vision_angle=90, alpha=.4)
