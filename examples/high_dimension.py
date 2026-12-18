"""Examples with many interacting coordinates and bounded output storage."""
import numpy as np
from scipy import sparse
import statphys as sp


def chain(n=4096):
    model = sp.SpringNetwork.ring(coupling=1., pinning=1.)
    r = sp.coupled_langevin(
        model, np.zeros(n), mode="underdamped", temperature=1.,
        dt=.02, burn_in=500, steps=500, stride=50, seed=42,
        observables={"neighbor": lambda t, x, v: np.mean(x*np.roll(x, 1)),
                     "x2": lambda t, x, v: np.mean(x*x)},
    )
    return r.moments["neighbor"].mean, r.moments["x2"].mean


def network(n=10000):
    # Row i feels its successor twice as strongly as its predecessor.
    i = np.arange(n)
    shift = sparse.csr_matrix((np.ones(n), (i, (i+1) % n)), shape=(n, n))
    model = sp.SpringNetwork(2*shift + shift.T, pinning=1.)
    r = sp.coupled_langevin(
        model, np.zeros((n, 3)), dt=.01, steps=200, stride=20,
        mode="overdamped", seed=1, store=True)
    return r.final_x.shape, r.series["x2"].shape


def field(n=128):
    # Site-wise double wells with periodic nearest-neighbor interactions.
    def force(t, x):
        return x - x**3 + .25*sum(
            np.roll(x, s, axis=a)-x for a in (0, 1) for s in (-1, 1))
    r = sp.generalized(force, np.zeros((n, n)), tau=.4, dt=.01,
                       steps=100, stride=50, seed=45)
    return r.x.shape, r.bath.shape


def diagonal_sde(n=10000):
    # Each row is a whole coupled system. Columns are sites within the row.
    def drift(x, t):
        return np.roll(x, 1, axis=1) - 2*x
    r = sp.solve_vector(drift, lambda x, t: .3+.05*np.tanh(x), np.zeros(n),
                        diagonal=True, paths=3, steps=100, stride=50,
                        dt=.01, method="milstein", seed=43,
                        diffusion_dx=lambda x, t: .05*(1-np.tanh(x)**2))
    return r.x.shape


def correlated_sde(n=10000):
    # Every edge noise drives two sites with opposite signs.
    i = np.arange(n)
    shift = sparse.csr_matrix((np.ones(n), (i, (i+1) % n)), shape=(n, n))
    b = shift - sparse.eye(n)
    def drift(x, t):
        return np.roll(x, 1, axis=1) + np.roll(x, -1, axis=1) - 2*x
    r = sp.solve_vector(drift, b, np.zeros(n), paths=2, steps=100,
                        stride=100, dt=.01, method="heun", seed=27)
    return r.x[-1].sum(axis=1)


def monte_carlo(n=2048):
    # Stationary Gaussian ring. The proposal scale decreases with dimension.
    def logp(x):
        return -.5*np.sum(x*x + (np.roll(x, 1)-x)**2)
    r = sp.metropolis_hastings(
        logp, np.zeros(n), samples=2000, burn_in=1000, scale=1./np.sqrt(n),
        store=False, observables={"x2": lambda x: np.mean(x*x)}, seed=15)
    return r.acceptance, r.moments["x2"].count


def jumps(n=10000):
    # Periodic mass transport. Every transition conserves the total.
    i = np.arange(n)
    shift = sparse.csr_matrix((np.ones(n, dtype=np.int64), (i, (i+1) % n)))
    changes = shift - sparse.eye(n, format="csr", dtype=np.int64)
    r = sp.tau_leap(np.full(n, 100), changes, lambda x: .1*x,
                    dt=.01, steps=100, stride=100, lower_bound=0, seed=11)
    return r.x[-1].sum()


def exact_jumps(n=10000):
    # A direct clock for transport on a ring. One hop per reaction.
    i = np.arange(n)
    shift = sparse.csr_matrix((np.ones(n, dtype=np.int64), (i, (i+1) % n)))
    changes = shift - sparse.eye(n, format="csr", dtype=np.int64)
    result = sp.jump_process(np.ones(n, dtype=np.int64), changes, lambda x: .1*x,
                             t_end=.25, seed=9, store=False)
    return result.events, result.final_state.sum(), result.time_average().sum()


if __name__ == "__main__":
    for case in (chain, network, field, diagonal_sde, correlated_sde, monte_carlo, jumps, exact_jumps):
        print(case.__name__, case())
