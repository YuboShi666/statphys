"""Five small simulations used in the StatPhys documentation gallery."""
import numpy as np
import statphys as sp


def waves(temperature=0.0005):
    """Two initial pulses moving toward each other on a periodic chain."""
    i = np.arange(160)
    left = np.exp(-0.5*((i-44)/10)**2)
    right = 0.85*np.exp(-0.5*((i-116)/12)**2)
    run = sp.underdamped(
        sp.SpringNetwork.ring(), left+right, v0=np.gradient(right-left),
        temperature=temperature, gamma=0.012, dt=0.15,
        steps=480, stride=8, seed=78)
    return run.x


def brownian():
    """Four walkers diffusing freely from the same point."""
    paths = sp.brownian(800, paths=4, dimensions=2, dt=0.01, seed=25)
    return paths.x


def ising():
    """A finite periodic magnet close to the critical temperature."""
    x0 = np.random.default_rng(10).choice([-1, 1], size=(64, 64))
    tc = 2 / np.log1p(np.sqrt(2))
    run = sp.sample_ising(x0, tc, burn_in=600, samples=100,
                          algorithm="wolff", seed=3)
    return run.final_spins


def fluctuations():
    """Three stationary Ornstein–Uhlenbeck signals."""
    return sp.ou_noise(360, dt=0.015, rate=1.5, paths=3, seed=12)


def xy():
    """A transient snapshot of a nonreciprocal planar magnet."""
    model = sp.NonreciprocalXY((32, 32), vision_angle=240)
    initial = model.initial_state("random", seed=8)
    run = sp.Langevin(model, temperature=0.15, dt=0.005).run(
        1400, initial=initial, stride=100, store=False, seed=22)
    return run.final_angles


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    walk = brownian()
    axes[0, 0].plot(walk[:, :, 0], walk[:, :, 1], linewidth=0.9)
    axes[0, 0].set(aspect="equal", title="Brownian motion")
    axes[0, 1].imshow(ising(), interpolation="nearest", cmap="RdBu")
    axes[0, 1].set_title("Critical Ising spins")
    axes[1, 0].plot(np.arange(360)*0.015, fluctuations())
    axes[1, 0].set_title("Ornstein–Uhlenbeck noise")
    angles = xy()
    axes[1, 1].quiver(np.cos(angles), np.sin(angles), angles, cmap="twilight")
    axes[1, 1].set(aspect="equal", title="Vision-cone XY")
    plt.figure()
    plt.imshow(waves(), origin="lower", aspect="auto", cmap="viridis")
    plt.xlabel("Site")
    plt.ylabel("Saved frame")
    plt.colorbar(label="Displacement")
    plt.show()
