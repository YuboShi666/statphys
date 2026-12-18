"""Compare four neighboring sites with four independent realizations."""
import numpy as np
import statphys as sp


def traces(model="ring", seed=42):
    kw = dict(steps=500, dt=.01, seed=seed)
    if model == "ring":
        obs = {str(i): lambda t, x, v, i=i: x[i] for i in range(4)}
        run = sp.coupled_langevin(
            sp.SpringNetwork.ring(pinning=1.), np.zeros(4096),
            store=True, observables=obs, **kw)
        return np.vstack([np.zeros(4), np.column_stack(list(run.series.values()))])
    if model == "brownian":
        return sp.brownian(paths=4, **kw).x[:, :, 0]
    if model == "ou":
        return sp.fast_langevin("ou", np.zeros(4), rate=2, **kw).x
    if model == "bridge":
        return sp.brownian_bridge(paths=4, **kw).x
    raise ValueError("choose ring, brownian, ou or bridge")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    plt.plot(np.arange(501)*.01, traces("ring", 42))
    plt.xlabel("Time")
    plt.ylabel("Position")
    plt.show()
