"""Generate the documentation's space-time plot with a fixed path."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import statphys as sp

if __name__ == "__main__":
    path = sp.underdamped(sp.SpringNetwork.ring(pinning=1.), np.zeros(128),
                          dt=.02, steps=2000, stride=5, seed=42)
    with sp.paper_style():
        fig, ax = plt.subplots(figsize=(7, 2.4), layout="constrained")
        im = ax.pcolormesh(path.t, np.arange(128), path.x.T, cmap="RdBu_r",
                           vmin=-2., vmax=2., shading="nearest", rasterized=True)
        ax.set(xlabel="Time", ylabel="Site")
        fig.colorbar(im, ax=ax, label="Displacement", pad=.025)
        fig.savefig(Path(__file__).resolve().parents[1]/"docs/_data/chain.png", dpi=180)
