import unittest

import numpy as np

import statphys as sp

try:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
except ImportError:
    mpl = None


@unittest.skipIf(mpl is None, "Matplotlib is optional")
class PaperPlots(unittest.TestCase):
    def test_scoped_style(self):
        data = {"temperature": [1, 2, 3], "energy": [-2, -1.8, -1.4], "e": [.1]*3}
        before = mpl.rcParams.copy()
        fig, panels = plt.subplots(1, 2)
        self.addCleanup(plt.close, fig)
        for letter, ax in zip("ab", panels):
            for n in range(3):
                sp.plot_scan(data, "energy", ax=ax, label=str(n), legend=False, error="e")
            self.assertIsNone(ax.get_legend())
            self.assertEqual([line.get_marker() for line in ax.lines], ["o", "s", "^"])
            self.assertEqual([line.get_color() for line in ax.lines],
                             ["#C82423", "#6BBE92", "#2878B5"])
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), data["energy"])
            self.assertTrue(all(s.get_visible() for s in ax.spines.values()))
            self.assertEqual(sp.panel_label(ax, letter).get_text(), f"({letter})")
        self.assertEqual(len(sp.paper_legend(ax, shared=True).texts), 3)
        fig.canvas.draw()
        for key in ("font.family", "mathtext.fontset", "axes.prop_cycle", "pdf.fonttype"):
            self.assertEqual(mpl.rcParams[key], before[key])

    def test_user_overrides(self):
        ax = sp.plot_scan({"temperature": [1, 2], "test": [2, 3]}, "test",
                          marker="", xlabel="X", ylabel="Y", color="black")
        self.addCleanup(plt.close, ax.figure)
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("X", "Y"))
        self.assertEqual(ax.lines[0].get_color(), "black")
