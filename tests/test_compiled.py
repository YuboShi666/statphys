"""Numerical and API checks for the optional user-equation compiler."""
from importlib.util import find_spec
import subprocess
import sys
import unittest

import numpy as np

import statphys as sp


def force(t, x, coupling):
    return x - x**3 + coupling * (np.roll(x, 1) + np.roll(x, -1) - 2*x) + .02*t


def amplitude(t, x, coupling):
    return .2 + .1*x + .01*t


def derivative(t, x, coupling):
    return .1


class BackendSelection(unittest.TestCase):
    def test_optional_dependency(self):
        # A base installation must work without importing LLVM.
        subprocess.run([sys.executable, "-c", """
import sys
import statphys as sp
sp.solve(0., 1., [1.], dt=.01, steps=2)
assert "numba" not in sys.modules
sys.modules["numba"] = None
try:
    sp.solve(0., 1., [1.], dt=.01, steps=2, backend="numba")
except ImportError as exc:
    assert "[jit]" in str(exc)
else:
    raise AssertionError("silently ignored a missing compiler")
"""], check=True)

    def test_explicit_selection(self):
        class UserMethod:
            def step(self, x, **options):
                return x

        kw = dict(dt=.1, steps=2)
        self.assertEqual(sp.solve(0., 1., [1.], **kw).backend, "numpy")
        with self.assertRaises(ValueError):
            sp.solve(0., 1., [1.], backend="unknown", **kw)
        with self.assertRaises(TypeError):
            sp.solve(force, .1, [1.], args=[1], **kw)
        with self.assertRaises(ValueError):
            sp.solve(0., 1., [1.], method=UserMethod(), backend="numba", **kw)

    def test_runtime_parameters(self):
        x = np.linspace(-1., 1., 5)
        dw = np.linspace(-.1, .1, 5)
        for c in (.1, .7):
            step = sp.integrators.EulerMaruyama().step
            y = step(x, drift=force, diffusion=amplitude, dW=dw, dt=.005, t=.3, args=(c,))
            expected = x + .005 * force(.3, x, c) + amplitude(.3, x, c) * dw
            np.testing.assert_allclose(y, expected, rtol=1e-14, atol=1e-15)


@unittest.skipUnless(find_spec("numba") is not None, "install statphys[jit]")
class Compiled(unittest.TestCase):
    def test_seeded_stream_and_parameter_scan(self):
        x = np.linspace(-.4, .6, 257)
        for c in (.5, .1):
            rng = np.random.default_rng(321)
            ref_rng = np.random.default_rng(321)
            kw = dict(dt=.01, steps=96, stride=8, args=(c,), store=True,
                      observables={"m2": lambda t, y: np.mean(y*y)})
            ref = sp.solve(force, c, x, seed=ref_rng, **kw)
            out = sp.solve(force, c, x, seed=rng, backend="numba", **kw)
            self.assertEqual(out.backend, "numba")
            np.testing.assert_allclose(out.x, ref.x, atol=3e-14, rtol=0)
            np.testing.assert_array_equal(out.t, ref.t)
            self.assertEqual(out.moments["m2"].count, 12)
            self.assertAlmostEqual(out.moments["m2"].mean, ref.moments["m2"].mean)
            self.assertEqual(rng.standard_normal(), ref_rng.standard_normal())
            np.testing.assert_array_equal(x, out.x[0])
            many = sp.solve(force, c, x, seed=321, backend="numba", dt=.01, steps=96, args=(c,))
            self.assertIsNone(many.x)
            np.testing.assert_array_equal(many.final_x, out.final_x)

    def test_multiplicative_manual_steps_and_run(self):
        x = np.linspace(-.5, .7, 24).reshape(4, 6)
        dw = np.random.default_rng(12).normal(size=(12, *x.shape)) * .05
        for cls in (sp.integrators.EulerMaruyama, sp.integrators.Heun, sp.integrators.Milstein):
            method = cls()
            kw = dict(dt=.0025, args=(.3,),
                      diffusion_dx=derivative if method.method == "milstein" else None)
            ref = method.run(force, amplitude, x, increments=dw, steps=len(dw), store=True, **kw)
            out = method.run(force, amplitude, x, increments=dw, steps=len(dw), store=True,
                             backend="numba", **kw)
            np.testing.assert_allclose(out.x, ref.x, rtol=0, atol=1e-14)
            y = x.copy()
            for i, frame in enumerate(dw):
                y = method.step(y, t=i*kw["dt"], dW=frame, drift=force, diffusion=amplitude,
                                backend="numba", **kw)
                np.testing.assert_allclose(y, out.x[i+1], rtol=0, atol=1e-14)

    def test_custom_stream_and_endpoint_hooks(self):
        calls = []

        class Stream:
            def increment(self, dt, shape):
                calls.append("draw")
                return np.full(shape, .2)

        def wrap(t, x):
            calls.append("wrap")
            return sp.boundary.periodic(x, 0., 1.)

        def measure(t, x):
            calls.append("sample")
            self.assertFalse(x.flags.writeable)
            return x.mean()

        kw = dict(dt=.1, steps=8, stride=2, after_step=wrap, increments=Stream(),
                  observables={"mean": measure}, store=True)
        x = np.zeros((3, 2))
        y = sp.solve(.1, [.3, 1.4], x, backend="numba", **kw)
        self.assertEqual(calls, ["draw", "wrap", "draw", "wrap", "sample"] * 4)
        ref = sp.solve(.1, [.3, 1.4], x, **kw)
        np.testing.assert_allclose(y.x, ref.x)

    def test_stencils_and_axes(self):
        def torque(t, x):
            return (sp.interactions.phase_ring(x, left=1.2, right=.8, axis=0)
                    + sp.operators.periodic_laplacian(x, spacing=.8))

        x0 = np.random.default_rng(2).normal(size=(7, 6))
        kw = dict(dt=.01, steps=10, seed=35)
        fast = sp.solve(torque, 1., x0, backend="numba", **kw)
        ref = sp.solve(torque, 1., x0, **kw)
        np.testing.assert_allclose(fast.final_x, ref.final_x, atol=5e-15, rtol=0)

    def test_coupled_thermostat(self):
        x = np.linspace(-.5, .5, 24).reshape(8, 3)
        for mode in ("overdamped", "underdamped"):
            kw = dict(mode=mode, args=(.6,), dt=.008, steps=55, burn_in=7, stride=5,
                      temperature=.6, mass=1.4, gamma=.7, store=True, seed=9)
            if mode == "underdamped":
                kw["v0"] = .3
            ref = sp.coupled_langevin(force, x, chunk_size=4, **kw)
            out = sp.coupled_langevin(force, x, chunk_size=3, backend="numba", **kw)
            self.assertEqual(out.backend, "numba")
            np.testing.assert_allclose(out.final_x, ref.final_x, atol=2e-14, rtol=0)
            if mode == "underdamped":
                np.testing.assert_allclose(out.final_v, ref.final_v, atol=2e-14, rtol=0)
            np.testing.assert_array_equal(out.t, ref.t)
            for key in ref.series:
                np.testing.assert_allclose(out.series[key], ref.series[key], atol=2e-14, rtol=0)

    def test_ou_discrete_variance(self):
        # Independent coordinates of one harmonic system with additive noise.
        h, k, steps = .02, 1.3, 60
        x = sp.solve(lambda t, x: -k*x, np.sqrt(2.), np.zeros(65536),
                     dt=h, steps=steps, backend="numba", seed=2026).final_x
        r = (1 - h*k)**2
        self.assertAlmostEqual(x.var(), 2*h * (1 - r**steps)/(1 - r), delta=.016)
        self.assertAlmostEqual(x.mean(), 0., delta=.015)

    def test_failures_do_not_fall_back(self):
        x = np.ones(4)
        kw = dict(steps=2, dt=.01, backend="numba")
        with self.assertRaises(ValueError):
            sp.solve(force, np.eye(4), x, diagonal=False, **kw)
        with self.assertRaises(ValueError):
            sp.solve(0., 1., 1., **kw)
        with self.assertRaises(ValueError):
            sp.solve(force, 1., x, method="milstein", **kw)
        with self.assertRaises(ValueError):
            sp.solve(lambda t, x: x[:-1], 0., x, **kw)
        with self.assertRaises(FloatingPointError):
            sp.solve(lambda t, x: x*np.inf, 0., x, **kw)
        with self.assertRaises(IndexError):
            sp.solve(lambda t, x: x[x.size], 0., x, **kw)

        def mutating(t, x):
            x[0] = 0.
            return x

        with self.assertRaisesRegex(TypeError, "could not compile"):
            sp.solve(mutating, 0., x, **kw)
        np.testing.assert_array_equal(x, 1.)
