"""Shared-noise convergence, time-series diagnostics and replay."""
import unittest

import numpy as np

import statphys as sp


class ScalarSDE(unittest.TestCase):
    def test_geometric_strong_convergence(self):
        # Compare to the exact lognormal solution for the very same Brownian paths.
        z = np.random.default_rng(81).normal(size=(128, 4096))
        a, b = .1, .6
        exact = np.exp(a-b*b/2 + b*z.sum(0)/np.sqrt(128))
        for method, order in (("milstein", 1.), ("euler", .5)):
            errors = []
            for n in (16, 32, 64, 128):
                k = len(z)//n
                noise = z.reshape(n, k, -1).sum(axis=1)/np.sqrt(k)
                out = sp.sde.solve(lambda x,t: a*x, lambda x,t: b*x, 1., steps=n,
                                   dt=1/n, paths=z.shape[1], method=method, stride=n, noise=noise)
                self.assertEqual(out.x.shape, (2, len(exact)))
                errors.append(np.mean(abs(out.x[-1]-exact)))
            measured = np.log2(errors[0]/errors[-1])/3
            self.assertAlmostEqual(measured, order, delta=.09)

    def test_conversion_and_shared_draws(self):
        b = lambda x,t: .5*x
        s = sp.convert_drift(0., b, .5, source="stratonovich", target="ito")
        np.testing.assert_allclose(s(np.array([1.,2.]), 2.), [.125, .25])
        z = np.array([[.2, -.4]])
        r = sp.sde.solve(0., b, [1.,2.], dt=.25, steps=1, paths=2,
                         method="heun", noise=z)
        u = .5*.5*z[0]
        np.testing.assert_allclose(r.x[-1], [1,2]*(1+u+.5*u**2))
        r = sp.sde.solve(s, b, [1.,2.], dt=.25, steps=1, paths=2,
                         method="milstein", diffusion_dx=.5, noise=z)
        np.testing.assert_allclose(r.x[-1], [1,2]*(1+u+.5*u**2))

    def test_stride_and_input_errors(self):
        kw = dict(drift=lambda x,t: t, diffusion=.2, x0=1., paths=2, dt=.01, steps=4200, seed=82)
        full = sp.sde.solve(**kw)
        short = sp.solve_sde(**kw, stride=140)
        np.testing.assert_array_equal(full.x[::140], short.x)
        np.testing.assert_allclose(full.t[::140], short.t)
        for bad in (dict(stride=13), dict(method="implicit"), dict(backend="cuda"),
                    dict(noise=np.ones((4200,2))), dict(diffusion_dx=.2), dict(x0=np.inf)):
            with self.assertRaises(ValueError):
                sp.sde.solve(**{**kw, **bad})
        with self.assertRaises(ValueError):
            sp.sde.solve(0., 1., 0., dt=.1, steps=20, noise=np.ones(20))


class Statistics(unittest.TestCase):
    def test_cross_correlations(self):
        x = np.array([.9, -1., .2, 1.7, 2.])
        y = np.roll(x, 2)
        ref = [np.mean((x[:len(x)-i]-x.mean())*(y[i:]-y.mean()))/(x.std()*y.std())
               for i in range(len(x))]
        np.testing.assert_allclose(sp.cross_correlation(x, y), ref)
        np.testing.assert_allclose(sp.cross_correlation(x, x, max_lag=3),
                                   sp.autocorrelation(x)[:4])
        np.testing.assert_allclose(sp.TimeSeries(y).autocorrelation(max_lag=2),
                                   sp.autocorrelation(y)[:3])

    def test_real_records(self):
        x = np.array([0., 1.+2j, 0.])
        for fn in (sp.TimeSeries, sp.time_averaged_msd, lambda v: sp.cross_correlation(v, v)):
            with self.assertRaises(ValueError):
                fn(x)

    def test_record_plot(self):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("requires the plot extra")
        s = sp.TimeSeries([0, 1, 4], dt=.25)
        fig = s.plot(ylabel="Position")
        try:
            ax, = fig.axes
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0., .25, .5])
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), s.values)
            self.assertEqual(ax.get_ylabel(), "Position")
        finally:
            plt.close(fig)

    def test_ou_time_scale(self):
        dt = .1
        x = sp.ou_noise(150000, dt=dt, rate=1., seed=13)[:,0]
        series = sp.analysis.TimeSeries(x, dt)
        exact = .5*dt/np.tanh(.5*dt)
        self.assertAlmostEqual(series.integrated_autocorrelation_time(), exact, delta=.12)
        self.assertAlmostEqual(series.effective_sample_size()*2*
                               series.integrated_autocorrelation_time(), len(x)*dt)
        f, p = series.power_spectrum(segment=256)
        self.assertEqual(f.shape, p.shape)
        self.assertEqual(f[-1], 5.)

    def test_mean_shift_and_passage(self):
        d = sp.TimeSeries(np.r_[np.zeros(24), 10., np.ones(24)]).stationarity(blocks=8)
        self.assertEqual(d.block_size, 6)
        self.assertEqual((d.difference, d.low, d.high), (1.,1.,1.))
        x = [[0., 1., 0.], [.5, 0., -.5], [1., 0., -2.]]
        np.testing.assert_equal(sp.first_passage(x, 1., dt=.2), [.4,0.,np.inf])
        self.assertEqual(sp.first_passage([3,1,-1], 1., dt=.5, direction="below"), .5)
        with self.assertRaises(ValueError):
            sp.TimeSeries([1.,1.,1.,1.]).effective_sample_size()
        with self.assertRaises(ValueError):
            sp.TimeSeries([1.,2.,3.,4.]).stationarity(blocks=5)

    def test_time_averaged_msd(self):
        x = np.random.default_rng(18).normal(size=115).cumsum()+1e5
        exact = [0.]+[np.mean((x[k:]-x[:-k])**2) for k in range(1,len(x))]
        np.testing.assert_allclose(sp.time_averaged_msd(x), exact, atol=1e-10)
