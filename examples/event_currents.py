"""Finite-time event laws, discretization bias and rare currents of a driven ring."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import skellam

import statphys as sp
from statphys.plotting import COLORS


RATES = np.array([[0., 2., 1.], [1., 0., 2.], [2., 1., 0.]])
INCREMENTS = RATES-RATES.T
RED, BLUE = COLORS[0], COLORS[2]


def hawkes_counts(ax):
    # Column j gives excitation caused by an event of mark j.
    args = dict(baseline=[1., .1], branching=[[.2, .1], [.8, .1]], decay=.7)
    t = np.linspace(0., 8., 81)
    target = np.array([sp.hawkes_mean(h, **args) for h in t[1:]])
    rng = np.random.default_rng(711)
    counts = np.empty((4096, 20, 2))
    for x in counts:
        path = sp.hawkes(t[-1], seed=rng, **args)
        for j in range(2):
            x[:, j] = np.searchsorted(path.t[path.marks == j], t[4::4], side="right")
    for j, color in enumerate([BLUE, RED]):
        ax.plot(t, np.r_[0, target[:, j]], color=color)
        ax.errorbar(t[4::4], counts[:, :, j].mean(0), yerr=counts[:, :, j].std(0, ddof=1)/64,
                    color=color, fmt="o" if j == 0 else "s", capsize=2., label=f"Channel {j}")
    ax.set(xlabel="Time $t$", ylabel=r"Mean count $\langle N_i(t)\rangle$", xlim=(0, 8))
    sp.paper_legend(ax, loc="upper left")


def leap_error(ax):
    # Independently escaping particles. Frozen intensities give a known Euler bias.
    n = np.array([4, 8, 16, 32, 64])
    initial = 4000
    exact = np.exp(-1.)
    mean, sem = [], []
    for k in n:
        run = sp.tau_leap([initial], [[-1]], sp.AffineRates([0.], [[1.]]),
                          steps=k, dt=1/k, stride=k, paths=8192, seed=70+int(k))
        values = run.x[-1, :, 0]/initial
        mean.append(exact-values.mean())
        sem.append(values.std(ddof=1)/np.sqrt(len(values)))
    ax.loglog(1/n, exact-(1-1/n)**n, color=".15", label="Frozen rates")
    ax.errorbar(1/n, mean, yerr=sem, fmt="o", color=RED, label="Tau-leap", capsize=2.)
    ax.set(xlabel=r"Step size $\Delta t$", ylabel="Survival fraction bias")
    sp.paper_legend(ax, loc="upper left")


def tilt(j):
    return np.log((j+np.sqrt(j*j+8.))/4.)


def rate_curve(ax):
    j = np.linspace(-2., 4., 201)
    s = tilt(j)
    exact = s*j-2*np.expm1(s)-np.expm1(-s)
    transformed = [sp.doob_transform(RATES, INCREMENTS, b)
                   for b in np.linspace(tilt(-2.), tilt(4.), 25)]
    ax.plot(j, exact, color=".15", label="Exact")
    ax.plot([p.current for p in transformed], [p.rate for p in transformed],
            "o", color=BLUE, label="Doob transform")
    ax.set(xlabel="Mean current $j$", ylabel="Rate function $I(j)$", xlim=(-2.1, 4.1))
    sp.paper_legend(ax, loc="upper center")


def rare_tail(ax):
    t = 20.
    k = np.arange(24, 71)
    # Reverse the signed count so the small probability is a lower CDF.
    target = skellam.cdf(-k, t, 2*t)
    ax.semilogy(k/t, target, color=".15", label="Exact")
    rows = []
    for m in k[::2]:
        j = m/t
        seed = 413+int(m)
        estimate = sp.current_tail(RATES, INCREMENTS, 0, t, threshold=j, bias=tilt(j),
                                   paths=12000, seed=seed, workers=4)
        rows.append([m, j, seed, estimate.hits, estimate.effective_hits, estimate.probability,
                     estimate.sem, target[m-k[0]]])
    with open("current_tail.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["net_count", "threshold", "seed", "proposal_hits", "effective_hits",
                         "estimate", "sem", "exact"])
        writer.writerows(rows)
    x = np.array(rows)
    ax.errorbar(x[:, 1], x[:, 5], yerr=x[:, 6], fmt="s", color=RED, capsize=2.,
                label="Reweighted")
    ax.set(xlabel="Threshold $j$", ylabel=r"$P(J_T/T \geq j)$", ylim=(1.e-10, 1.))
    sp.paper_legend(ax, loc="lower left")
    print("P(J >= 70), SEM and exact probability", *rows[-1][-3:])


def figure():
    with sp.paper_style():
        fig, axes = plt.subplots(2, 2, figsize=(8., 5.9), layout="constrained")
        for i, (ax, fn) in enumerate(zip(axes.flat, (hawkes_counts, leap_error, rate_curve, rare_tail))):
            fn(ax)
            sp.style_axes(ax)
            sp.panel_label(ax, "abcd"[i], x=-.18, y=1.035)
        return fig


if __name__ == "__main__":
    fig = figure()
    fig.savefig("event_currents.png", dpi=240)
    fig.savefig("event_currents.pdf")
