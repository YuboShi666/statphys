"""Many-body overdamped dynamics."""
from dataclasses import dataclass, field
from math import prod

import numpy as np

from ..backends import array_module, reference
from ..backends.cpp import kernels
from ..core import finite, integer, positive
from ..models import NonreciprocalXY
from ..observables import OnlineMoments
from ..observables.angles import _angles

# Order matches the dispatch in backends/cpp/xy.cpp.
_OBSERVABLES = ("magnetization", "correlation", "vortex_density", "entropy_production",
                "directed_energy", "column_x", "column_y")
_LABELS = ("Magnetization $m$", "Correlation $C_1$", "Vortex density $\\rho_v$",
           "Entropy rate $\\dot{s}/k_\\mathrm{B}$", "Directed energy", "Column $m_x$", "Column $m_y$")


@dataclass
class XYResult:
    """Summary moments, optional sampled traces, and the final configuration."""

    final_angles: np.ndarray
    moments: dict[str, OnlineMoments]
    t: np.ndarray | None
    series: dict[str, np.ndarray]
    backend: str
    block_means: dict[str, np.ndarray] = field(default_factory=dict)

    def plot(self):
        """Render retained observables with one panel per series."""
        if self.t is None:
            raise ValueError("rerun with store=True to plot time traces")
        import matplotlib.pyplot as plt

        from ..visualization.plotting import (
            COLORS,
            panel_label,
            paper_style,
            style_axes,
        )

        n = len(self.series)
        cols = 2 if n > 1 else 1
        rows = (n + cols-1)//cols
        with paper_style():
            fig, axes = plt.subplots(rows, cols, squeeze=False,
                                     figsize=(3.9*cols, 3.*rows), layout="constrained")
            for i, (name, values) in enumerate(self.series.items()):
                ax = axes.flat[i]
                ax.plot(self.t, values, color=COLORS[i % len(COLORS)], marker="o" if len(values)==1 else "")
                ax.set(xlabel="Time $t$", ylabel=_LABELS[_OBSERVABLES.index(name)])
                style_axes(ax)
                if n > 1:
                    panel_label(ax, "abcdefg"[i])
            for ax in list(axes.flat)[n:]:
                ax.remove()
            return fig


class Langevin:
    """Synchronous Euler–Maruyama or Heun solver for periodic XY models."""

    def __init__(self, model, *, temperature, dt, gamma=1., k_b=1.,
                 backend="cpu", precision="float64", method="euler"):
        if not isinstance(model, NonreciprocalXY):
            raise TypeError("expected XY or NonreciprocalXY")
        if precision != "float64":
            raise ValueError("only float64 is supported")
        if method not in ("euler", "heun"):
            raise ValueError("expected euler or heun")
        self.method = method
        self.model = model
        self.dt = positive(dt, "dt")
        self.h = positive(self.dt/positive(gamma, "gamma"), "dt/gamma")
        self.kt = finite(positive(k_b, "k_b")*finite(temperature, "temperature", minimum=0),
                         "thermal energy")
        self.sigma = finite(np.sqrt(2*self.kt*self.h), "noise amplitude")
        self.xp = array_module(backend)
        self.backend = backend

    def run(self, steps, *, initial=None, burn_in=0, stride=1,
            observables=("magnetization", "correlation", "vortex_density"),
            store=True, seed=None, chunk_size=None, noise=None, sample_at="end",
            block_samples=None):
        """Record at the start or end of each stride after a separate burn-in.

        Optional block_samples counts recorded observations per consecutive
        block. Only complete blocks are accepted. Their means are available
        even with store=False and may be correlated within a trajectory.

        The entropy observable estimates a steady-state time-reversal rate per
        spin from every lifted Euler increment, in units of k_B per unit time.
        """
        steps = integer(steps, "steps")
        burn_in = integer(burn_in, "burn_in", 0)
        stride = integer(stride, "stride")
        names = (observables,) if isinstance(observables, str) else tuple(observables)
        if sample_at not in ("start", "end"):
            raise ValueError("sample_at must be start or end")
        before = sample_at == "start"
        if before and "entropy_production" in names:
            raise ValueError("interval rates require end sampling")
        if steps % stride:
            raise ValueError("stride must divide production steps")
        count = steps//stride
        if block_samples is not None:
            block_samples = integer(block_samples, "block_samples")
            if count % block_samples:
                raise ValueError("block_samples must divide the number of observations")
        if not names or len(set(names)) != len(names) or not set(names) <= set(_OBSERVABLES):
            raise ValueError(f"choose distinct observables from {_OBSERVABLES}")
        if "entropy_production" in names and not self.kt:
            raise ValueError("entropy production requires positive temperature")
        if "entropy_production" in names and (self.method != "euler" or self.model.driven):
            raise ValueError("this path ratio requires undriven Euler dynamics")
        if noise is not None:
            noise = np.asarray(noise, float)
            if noise.shape != (burn_in+steps, *self.model.size) or not np.isfinite(noise).all():
                raise ValueError("supply standard normal innovations for every step, including burn-in")
        if chunk_size is None:
            chunk_size = max(1, min(4096, (2**21)//prod(self.model.size)))
        chunk_size = integer(chunk_size, "chunk_size")
        xp = self.xp
        rng = xp.random.default_rng(seed)
        shape = self.model.size
        if initial is None:
            theta = rng.uniform(0., 2*np.pi, size=shape)
        else:
            if isinstance(initial, str):
                initial = self.model.initial_state(initial, seed=rng if xp is np else seed)
            theta = xp.asarray(_angles(initial, shape))
        blocks = (np.zeros((count//block_samples, len(names)))
                  if block_samples is not None else None)
        traces = np.empty((count, len(names))) if store else None
        moments = {name: OnlineMoments() for name in names}
        written = 0
        for total, selected in ((burn_in, ()), (steps, names)):
            entropy = 0.
            codes = [_OBSERVABLES.index(name) for name in selected]
            for start in range(0, total, chunk_size):
                size = (min(total-start, chunk_size), *shape)
                tick = start + (burn_in if selected else 0)
                if noise is None:
                    z = rng.standard_normal(size) if self.sigma else xp.zeros(size)
                else:
                    z = xp.asarray(noise[tick:tick+size[0]])
                if self.backend == "cpu":
                    theta, block, entropy = kernels().xy_advance(
                        theta, z, self.h, self.sigma, self.kt, self.model.couplings,
                        self.model.half_angle, stride, start % stride, entropy, codes,
                        self.model.alpha, self.model.drive, self.dt, tick, self.method == "heun", before)
                else:
                    theta, block, entropy = reference.advance(
                        self.model, theta, z, self.h, self.sigma, self.kt,
                        stride, start % stride, entropy, selected, xp,
                        self.dt, tick, self.method == "heun", before)
                if not selected or not len(block):
                    continue
                if xp is not np:
                    block = xp.asnumpy(block)
                if "entropy_production" in names:
                    block[:, names.index("entropy_production")] /= stride*self.dt
                for j, name in enumerate(names):
                    moments[name].update(block[:, j])
                if blocks is not None:
                    # A noise chunk can begin or end partway through a block.
                    first, offset = divmod(written, block_samples)
                    starts = np.r_[0, np.arange(block_samples-offset, len(block), block_samples)]
                    blocks[first:first+len(starts)] += np.add.reduceat(block, starts, axis=0)
                if store:
                    traces[written:written+len(block)] = block
                written += len(block)
        if xp is not np:
            theta = xp.asnumpy(theta)
        if not np.isfinite(theta).all():
            raise FloatingPointError("nonfinite angles, check integration parameters")
        times = (burn_in + (np.arange(count)+int(not before))*stride)*self.dt if store else None
        series = {name: traces[:, j] for j, name in enumerate(names)} if store else {}
        means = {}
        if blocks is not None:
            blocks /= block_samples
            means = {name: blocks[:, j] for j, name in enumerate(names)}
        return XYResult(theta, moments, times, series, self.backend, means)
