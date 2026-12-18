"""Online reductions without storing sample histories."""
from dataclasses import dataclass

import numpy as np


@dataclass
class OnlineMoments:
    """Mergeable scalar moments. Variance uses the population convention."""

    count: int = 0
    mean: float = 0.
    m2: float = 0.

    def update(self, values):
        x = np.asarray(values, dtype=float).ravel()
        if not x.size or not np.isfinite(x).all():
            raise ValueError("expected finite nonempty observations")
        center = float(x.mean())
        deviations = x - center
        return self.merge(OnlineMoments(x.size, center, float(deviations @ deviations)))

    def merge(self, other):
        if not other.count:
            return self
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta**2 * (self.count * other.count / total)
        self.mean += delta * (other.count / total)
        self.count = total
        return self

    @property
    def variance(self):
        return self.m2 / self.count if self.count else np.nan


class OnlineObservables:
    """Reduce named scalar measurements without retaining states or a time series."""

    def __init__(self, functions):
        self._functions = dict(functions)
        if any(not isinstance(k, str) or not k or not callable(fn)
               for k, fn in self._functions.items()):
            raise ValueError("expected named observable callbacks")
        self.moments = {key: OnlineMoments() for key in self._functions}

    def update(self, t, x, *extra):
        """Measure fn(t, x, *extra) on borrowed arrays and return the current values."""
        values = {}
        for name, fn in self._functions.items():
            raw = np.asarray(fn(t, x, *extra))
            if raw.ndim or raw.dtype.kind not in "biuf" or not np.isfinite(raw):
                raise ValueError(f"observable {name} must return a finite real scalar")
            values[name] = float(raw)
        for name, value in values.items():
            self.moments[name].update(value)
        return values
