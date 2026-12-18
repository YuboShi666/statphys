"""Four numerical checks of Gaussian noise, stochastic transport and SDE solvers."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram

import statphys as sp
from statphys.plotting import COLORS


def covariance(t):
    return np.exp(-.35*t)*np.cos(2.5*t)


def spectrum(f):
    return .06 + np.exp(-((f-1.2)/.28)**2) + .5*np.exp(-((f-3.)/.4)**2)


def strong_errors():
    # Common Brownian paths isolate discretization error from sampling noise.
    finest = 256
    z = np.random.default_rng(834).normal(size=(finest, 8192))
    a, b = .1, .6
    exact = np.exp(a-.5*b*b + b*z.sum(axis=0)/np.sqrt(finest))
    steps = 2**np.arange(3, 9)
    errors = {}
    for method in ("euler", "milstein"):
        errors[method] = []
        for n in steps:
            factor = finest//n
            coarse = z.reshape(n, factor, -1).sum(axis=1)/np.sqrt(factor)
            r = sp.sde.solve(lambda x, t: a*x, lambda x, t: b*x, 1.,
                             dt=1/n, steps=n, stride=n, paths=z.shape[1],
                             method=method, noise=coarse)
            errors[method].append(np.mean(abs(r.x[-1]-exact)))
    return 1/steps, errors


def figure():
    red, blue = COLORS[0], COLORS[2]
    with sp.paper_style():
        fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(7.8, 5.9))
        ax, bx, cx, dx = axes.flat
        t = .05*np.arange(161)
        x = sp.noise.generate("covariance", samples=len(t), dt=.05, paths=8192,
                              covariance=covariance, seed=102)
        ax.plot(t, covariance(t), color="0.18", label="Target")
        ax.plot(t[::4], (x*x[0]).mean(1)[::4], "o", color=blue, label="Sample")
        ax.set(xlabel=r"Lag $\tau$", ylabel=r"Covariance $C(\tau)$", xlim=(0,8))
        sp.paper_legend(ax, loc="upper right")

        y = sp.noise.generate("psd", samples=512, dt=.1, paths=1024, psd=spectrum, seed=132)
        f, p = periodogram(y, fs=10., axis=0, detrend=False)
        bx.plot(f, spectrum(f), color="0.18", label="Target")
        bx.plot(f[::4], p.mean(1)[::4], "o", color=red, label="Sample")
        bx.set(xlabel=r"Frequency $f$", ylabel=r"Power density $S(f)$", xlim=(0,5), ylim=(0,1.2))
        sp.paper_legend(bx, loc="upper right")

        r = sp.telegraph_walk(500, dt=.04, speed=1., rate=1., paths=4096, seed=4)
        t = r.t[1:]
        exact = t+.5*np.expm1(-2*t)
        selected = np.unique(np.geomspace(1, len(t), 30).astype(int))-1
        cx.loglog(t, exact, color="0.18", label="Exact")
        cx.loglog(t[selected], (r.x[1:][selected]**2).mean(axis=1), "o", color=blue,
                  label="Telegraph walk")
        cx.set(xlabel=r"Time $t$", ylabel=r"Displacement $\langle x^2(t)\rangle$")
        sp.paper_legend(cx, loc="lower right")

        h, errors = strong_errors()
        for method, marker, color in (("euler", "o", blue), ("milstein", "s", red)):
            slope = np.polyfit(np.log(h), np.log(errors[method]), 1)[0]
            print(f"{method} fitted strong order {slope:.3f}")
            dx.loglog(h, errors[method], marker=marker, color=color,
                      label=rf"{method.title()} ($p={slope:.2f}$)")
        dx.set(xlabel=r"Step size $\Delta t$", ylabel=r"Mean absolute error at $t=1$")
        sp.paper_legend(dx, loc="upper left")
        for i, axis in enumerate(axes.flat):
            sp.style_axes(axis)
            sp.panel_label(axis, "abcd"[i], x=-.18, y=1.035)
        return fig


if __name__ == "__main__":
    fig = figure()
    fig.savefig("processes.png", dpi=240)
    fig.savefig("processes.pdf")
