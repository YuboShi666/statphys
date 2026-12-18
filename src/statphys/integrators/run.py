"""Streaming execution of single-system stochastic steps."""
from dataclasses import dataclass

import numpy as np

from ..core import integer, positive, real_array
from ..noise import Wiener
from ..observables import OnlineMoments, OnlineObservables
from .steps import EulerMaruyama, Heun, Milstein, _driver_shape, _validate_method

_METHODS = {cls.method: cls for cls in (EulerMaruyama, Heun, Milstein)}


@dataclass
class IntegrationResult:
    """Final state and sampled moments. Optional t and x include the initial state."""

    final_x: np.ndarray
    moments: dict[str, OnlineMoments]
    t: np.ndarray | None
    x: np.ndarray | None
    backend: str = "numpy"


def solve(drift, diffusion, x0, *, dt, steps, method="euler", diagonal=True,
          diffusion_dx=None, seed=None, increments=None, after_step=None,
          observables=None, stride=1, store=False, backend="numpy", args=()):
    """Integrate one array-valued state with time-first callbacks and online measurements.

    Use euler (Itô), heun (Stratonovich), milstein (local diagonal Itô),
    or an object implementing the same step contract. Increments are dW,
    already scaled by sqrt(dt), of shape (steps, *state_shape) by default.
    Set diagonal=False for a vector state and constant (state, drivers)
    matrix with increments of shape (steps, drivers). A supplied stream
    can implement increment(dt, shape) instead of storing all increments.

    The optional after_step(t, x) returns the updated state at the end of
    every step before measurement. Observables map names to scalar functions
    of (t, x) sampled every stride. Only store=True saves the state history.

    Use backend="numba" for compiled diagonal updates on array states.
    Coefficient functions take (t, x, *args). Pass changing parameters in
    the args tuple. Python observers and after_step retain their signatures.
    """
    h, n, s = positive(dt, "dt"), integer(steps, "steps"), integer(stride, "stride")
    positive(n * h, "duration")
    if n % s or not isinstance(store, (bool, np.bool_)):
        raise ValueError("stride must divide steps and store must be boolean")
    if after_step is not None and not callable(after_step):
        raise TypeError("after_step must be callable")
    if isinstance(method, str):
        if method not in _METHODS:
            raise ValueError("choose euler, heun or milstein")
        method = _METHODS[method]()
    if not callable(getattr(method, "step", None)):
        raise TypeError("method must provide step()")
    if backend not in ("numpy", "numba"):
        raise ValueError("choose backend='numpy' or 'numba'")
    if not isinstance(args, tuple):
        raise TypeError("args must be a tuple")
    x = real_array(x0, "x0").copy()
    if not x.size:
        raise ValueError("expected a nonempty initial state")
    shape = x.shape
    drivers = _driver_shape(x, diffusion, diagonal)
    if increments is not None and seed is not None:
        raise ValueError("supply increments or seed, not both")
    if increments is None:
        increments = Wiener(seed)
    draw = getattr(increments, "increment", None)
    if draw is None:
        increments = real_array(increments, "increments")
        if increments.shape != (n, *drivers):
            raise ValueError("increments must contain one dW for every step")
    recorder = OnlineObservables({} if observables is None else observables)
    advance = None
    block = 1
    options = {"args": args} if args else {}
    if backend == "numba":
        if type(method) not in _METHODS.values():
            raise ValueError("custom step objects require backend='numpy'")
        _validate_method(method.method, diagonal, diffusion_dx)
        from ..backends.numba import prepare

        advance = prepare(method.method, drift, diffusion, diffusion_dx, x, diagonal, args)
        rng = increments.rng if type(increments) is Wiener else None
        if after_step is None and (rng is not None or draw is None):
            block = s if store or recorder.moments else n
    times = h * np.arange(0, n + 1, s) if store else None
    history = np.empty((1 + n // s, *shape)) if store else None
    if store:
        history[0] = x
    for i in range(0, n, block):
        stop = i + block
        end = stop * h
        if advance is None:
            dw = draw(h, drivers) if draw is not None else increments[i]
            x = method.step(x, t=i*h, dt=h, dW=dw, drift=drift, diffusion=diffusion,
                            diagonal=diagonal, diffusion_dx=diffusion_dx, **options)
        else:
            # Keep arbitrary streams and endpoint hooks in Python, in time order.
            frames = None
            if draw is None:
                frames = increments[i:stop]
            elif rng is None:
                dw = real_array(draw(h, drivers), "dW")
                if dw.shape != drivers:
                    raise ValueError("incorrect shape for dW")
                frames = dw[None, ...]
            x = advance(x, h, i, stop, frames, rng, 0.)
        if after_step is not None:
            x = after_step(end, x)
        x = real_array(x, "updated state")
        if x.shape != shape:
            raise ValueError("step and after_step must preserve the state shape")
        if stop % s == 0:
            if recorder.moments:
                view = x.view()
                view.flags.writeable = False
                recorder.update(end, view)
            if store:
                history[stop // s] = x
    return IntegrationResult(x, recorder.moments, times, history, backend)
