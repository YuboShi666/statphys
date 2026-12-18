"""Compare nonreciprocal diffusion and memory dynamics with analytic laws."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.special import rgamma

import statphys as sp
from statphys.plotting import COLORS


def coupled(left, right):
    a = np.array([[-.55, 1.6], [-1.1, -.4]])
    b = np.array([[.8, 0.], [.2, .55]])
    cov = np.array([[1., .5], [.5, 1.]])
    x0 = np.array([1., 0.])
    result = sp.sde.linear(a, b, x0, dt=.05, steps=160, paths=8192,
                           driver_cov=cov, seed=37, workers=4, store=False)
    t = result.t
    f = np.array([expm(a*time) for time in t])
    stationary = solve_continuous_lyapunov(a, -b@cov@b.T)
    target = stationary-f@stationary@f.transpose(0, 2, 1)
    j = slice(None, None, 4)
    for i, (color, label) in enumerate(((COLORS[2], "x"), (COLORS[0], "y"))):
        left.plot(t, (f@x0)[:, i], color=color)
        left.errorbar(t[j], result.mean[j, i], yerr=result.sem[j, i], fmt="o" if i==0 else "s",
                      color=color, label=rf"$\langle {label}\rangle$", capsize=1.8)
        right.plot(t, target[:, i, i], color=color)
        right.plot(t[j], result.variance[j, i], "o" if i==0 else "s",
                   color=color, label=rf"$C_{{{label}{label}}}$")
    right.plot(t, target[:, 0, 1], color=".2")
    right.plot(t[j], result.covariance[j, 0, 1], "^", color=".2", label=r"$C_{xy}$")
    left.set(xlabel="Time $t$", ylabel="Ensemble mean", xlim=(0, 8))
    right.set(xlabel="Time $t$", ylabel="Covariance", xlim=(0, 8), ylim=(-.08, 1.05))
    sp.paper_legend(left, loc="upper right")
    sp.paper_legend(right, loc="upper right", ncol=3)


def relaxation(ax):
    p = 8192
    v0 = np.random.default_rng(11).normal(size=p)
    r = sp.gle.fractional(0., 0., v0, dt=.025, steps=320, stride=5, alpha=.5,
                          paths=p, seed=131)
    t = np.linspace(0., 8., 321)
    # The Mittag-Leffler series is well conditioned on this short interval.
    target = np.polynomial.polynomial.polyval(-t**1.5, rgamma(1+1.5*np.arange(80)))
    ax.axhline(0., color=".7", linewidth=.65)
    ax.plot(t, target, color=".15", label="Continuum")
    values = r.v*r.v[0]
    ax.errorbar(r.t[::2], values.mean(1)[::2], yerr=values.std(1, ddof=1)[::2]/np.sqrt(p),
                fmt="o", color=COLORS[2], label="Fractional GLE", capsize=2.)
    ax.set(xlabel="Time $t$", ylabel=r"$\langle v(t)v(0)\rangle$", xlim=(0, 8))
    sp.paper_legend(ax, loc="upper right")


def convergence(ax):
    modes = dict(gamma=[.8, .3], tau=[.5, .9])
    step_counts = np.array([10, 20, 40, 80, 160])
    errors = []
    for n in step_counts:
        args = dict(dt=2./n, steps=n, temperature=0., mass=1.2)
        ref = sp.gle.prony(1., .7, stiffness=.4, **modes, **args)
        r = sp.gle.solve(lambda x, t: -.4*x, 1., .7,
                         kernel=lambda t: sp.gle.prony_kernel(t, **modes), **args)
        errors.append([abs(r.x[-1, 0]-ref.x[-1, 0]), abs(r.v[-1, 0]-ref.v[-1, 0])])
    h = 2./step_counts
    for i, name in enumerate(("Position", "Velocity")):
        y = np.array(errors)[:, i]
        slope = np.polyfit(np.log(h), np.log(y), 1)[0]
        print(f"{name} fitted order {slope:.4f}")
        ax.loglog(h, y, "o-" if i==0 else "s-", color=COLORS[2] if i==0 else COLORS[0],
                  label=rf"{name} ($p={slope:.2f}$)")
    ax.set(xlabel=r"Step size $\Delta t$", ylabel=r"Absolute error at $t=2$")
    sp.paper_legend(ax, loc="upper left")


def figure():
    with sp.paper_style():
        fig, axes = plt.subplots(2, 2, figsize=(8., 5.9), layout="constrained")
        coupled(*axes[0])
        relaxation(axes[1, 0])
        convergence(axes[1, 1])
        for i, ax in enumerate(axes.flat):
            sp.style_axes(ax)
            sp.panel_label(ax, "abcd"[i], x=-.18, y=1.035)
        return fig


if __name__ == "__main__":
    fig = figure()
    fig.savefig("coupled_memory.png", dpi=240)
    fig.savefig("coupled_memory.pdf")
