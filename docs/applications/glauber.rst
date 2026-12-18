Constrained Monte Carlo for nonreciprocal XY spins
===================================================

Does a random single-spin update recover the magnetization of Langevin
dynamics when a neighbor can enter or leave the vision cone during the move?
Compare three simulations of the same periodic lattice.

Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
`Hamiltonian description of non-reciprocal interactions <https://doi.org/10.1038/s41567-026-03317-0>`__,
*Nature Physics* **22**, 1350–1359 (2026), Eq. (6) and
`Fig. 3 <https://www.nature.com/articles/s41567-026-03317-0/figures/3>`__.
For the update rule see also `arXiv v5 <https://arxiv.org/abs/2505.05246v5>`__, Supplementary Eqs. (S.167–168).

:ref:`Cite the constrained method <citing-individual-methods>` ·
:download:`Download BibTeX <../_data/Shi2026Hamiltonian.bib>` ·
`Research data <https://doi.org/10.5281/zenodo.19427734>`__

.. image:: ../_data/glauber.png
   :alt: Magnetization and directed energy fluctuations for three dynamics. Selfish updates retain more order near T/J of 0.79.

Solid curves with markers show **new StatPhys runs** at L = 20.
Dashed curves connect selected points read from Fig. 3 at L = 100.
Bars show the standard deviation of magnetization. Only the coldest selfish point uses the extended warm-up described below.

Run the native sampler
----------------------

Use the :doc:`current checkout </en/install>` for :ref:`sp.constrained_glauber <api-constrained_glauber>`.
The paper's half-angle :math:`\Psi=0.85\pi` corresponds to a **full aperture of 306 degrees**.
The proposal half-width is in radians. Take :math:`J=k_B=1`.

.. code-block:: python

   import statphys as sp

   model = sp.NonreciprocalXY((20, 20), vision_angle=306)
   run = sp.constrained_glauber(model, .79, sweeps=1000, burn_in=500,
                                stride=10, delta=.1, seed=42)
   print(run.t[[0, -1]], run.moments["magnetization"].mean)

One sweep makes 400 independent site selections with replacement on this
lattice. The 100 observations span sweeps 510 through 1,500 including warm-up.
This short run checks the interface. For the comparison below, use the longer
protocol. The CPU kernel updates four outgoing bonds per attempt, stores one
angle per site and measures the full lattice at each saved time.

With :ref:`sp.cone_monte_carlo <api-cone_monte_carlo>`, multiply all three counts by
the number of sites and specify ``rule="constrained", diff_max=.1``.
Its original ``"averaged"`` rule is identical at equal widths, with a default
width of :math:`\pi/11`. At small :math:`\Delta`, one constrained sweep
corresponds to approximately :math:`\Delta^2/(12T)` Langevin time units
at unit friction. This leading-order relation does not match individual paths.

Why the order of operations matters
------------------------------------

In the embedded system the auxiliary spin points opposite to the real spin,
:math:`\varphi_i=\theta_i+\pi`. Rotate one real spin by a uniform increment
in :math:`[-\Delta,\Delta]`. Pair the new real field with the old mirror,
then the old real field with the new mirror.

.. math::

   \Delta E = \tfrac12 [H(\theta',\varphi)-H(\theta,\varphi')], \qquad
   p = \frac{1}{1+\exp(\Delta E/T)}.

On the mirror manifold each matched Hamiltonian vanishes. Subtracting two
matched energies would give acceptance 1/2 for every move. The crossed pair
instead gives the following local expression after the auxiliary fields cancel.

.. math::

   \Delta E = \sum_j \frac{J_{ij}(\theta_i')+J_{ij}(\theta_i)}{2}
   [\cos(\theta_i-\theta_j)-\cos(\theta_i'-\theta_j)].

If an outgoing bond opens during the trial, its coefficient is half its
open value. The **selfish** rule subtracts the old outgoing energy from the new
one, including the gate change. The **joint** rule also includes incoming
bonds. At full aperture with uniform coupling, the constrained increment
equals the ordinary XY energy change with each bond counted once.

Build the update from basic components
---------------------------------------

Run the two-layer expression on a small lattice. Then swap just the
increment for :ref:`sp.cone_delta_energy <api-cone_delta_energy>` using the
same random draws. Both functions take an absolute proposed angle in radians.
The full Python loop and the native sampler use different random generators.
StatPhys excludes exact hard-cone boundary ties for apertures below 360 degrees.

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. insert-MIRROR

Compare both panels of Fig. 3
------------------------------

At :math:`T/J\approx0.7898`, compare the absolute magnetization and the
fluctuation statistic :math:`C_v=\mathrm{Var}(H_{SS})/(L T)^2`.
Use the total ``directed_energy`` from Eq. (3) without halving it.
This statistic need not equal a thermodynamic response out of equilibrium.

.. list-table::
   :header-rows: 1

   * - Method
     - Mean m ± SEM
     - Fig. 3 m
     - Run Cᵥ
     - Fig. 3 Cᵥ
   * - Constrained
     - 0.6844 ± 0.0084
     - 0.4361
     - 4.008
     - 7.475
   * - Langevin
     - 0.6620 ± 0.0111
     - 0.4020
     - 5.003
     - 7.536
   * - Selfish
     - 0.7926 ± 0.0025
     - 0.7865
     - 7.587
     - 8.939

At this temperature the constrained and Langevin means differ by 0.0224,
compared with 0.1306 for selfish and Langevin. Both former means exceed
the corresponding large-lattice readings. At T/J ≈ 0.8271 the constrained
window still shows a drift of +0.0427 ± 0.0170 (replica SEM). Interpret the
finite-time curves as a comparison of trends.

How much does the observation window matter?
---------------------------------------------

.. image:: ../_data/glauber_warmup.png
   :alt: Three of eight selfish trajectories rise from near 0.75 to 0.98 after longer warm-up. Pooled Cv falls from 41.74 to 0.849.

Each line on the left follows one seed. Horizontal offsets separate overlapping
points. On the right the variance includes the spread between trajectories.
The dashed lines are the Fig. 3 readings at the same temperature.

At T/J ≈ 0.2864, after 10,000 warm-up sweeps, three of eight
selfish runs had mean magnetization around 0.75 and the others around 0.98.
Pooling the groups gave a fluctuation statistic of 41.74. Replaying the same
seeds with 100,000 warm-up sweeps and keeping the next 10,000 yielded
m = 0.9841 and Cᵥ = 0.849 (Fig. 3 ≈ 0.9840 and 0.890).
Only this point on the temperature curves uses the longer warm-up. Both CSVs keep the
``baseline`` and ``long`` windows. These paired windows share streams and
must not be counted as independent samples.

**Finite size.** The change above occurs at fixed L = 20. The discrepancy
with Fig. 3 near the transition may also reflect the smaller system size.
A size sweep with converged observation windows would be needed to separate
these effects.

Reproduce the comparison
-------------------------

:download:`constrained_glauber.py <../../examples/constrained_glauber.py>` ·
:download:`basic.py <../../examples/basic.py>` ·
:download:`glauber.csv <../_data/glauber.csv>` ·
:download:`glauber_replicas.csv <../_data/glauber_replicas.csv>` ·
:download:`glauber_fig3.csv <../_data/glauber_fig3.csv>`

Run the first command for a quick check. The second runs the 384 trajectories plus eight warm-up checks
and writes two CSVs and two plots under ``glauber-results/``. The third redraws
the checked-in data without simulating. Plotting requires the plot extra.

.. code-block:: console

   $ python examples/constrained_glauber.py
   $ python examples/constrained_glauber.py --study --workers 3 --reference docs/_data/glauber_fig3.csv
   $ python examples/constrained_glauber.py --redraw --out docs/_data --reference docs/_data/glauber_fig3.csv

* The ordered start has every angle zero. At each of 16 temperatures,
  :ref:`sp.replica_scan <api-replica_scan>` assigns eight independent seeds per
  method from root seed 250505246. The CSV stores the individual seeds.
* Constrained Glauber uses :math:`200L^4` attempts at :math:`\Delta=0.1`,
  sampling every sweep over the last :math:`50L^4` attempts. Euler Langevin
  uses :math:`100L^2` synchronous steps of 0.01, saving the last half.
  The selfish control uses a uniform full-circle proposal and :math:`50L^2`
  sweeps, saving the last half. Its width and run length are teaching choices.
* ``m_sd`` pools snapshots across equal-length replicas, including fluctuations
  between their means. ``m_sem`` divides the sample standard deviation of the
  eight trajectory means by :math:`\sqrt{8}`. ``drift`` subtracts first-half from
  second-half mean magnetization in the saved window. Small drift alone cannot
  establish stationarity. Check random starts and longer windows as in the
  :doc:`XY relaxation experiment </en/xy-study>`.
* The reference CSV uses the vector curves on page 5 of arXiv v5, calibrated with
  the 0.3 and 0.9 temperature ticks and the 0–0.9 and 0–15 vertical ticks.
  Temperatures follow the inferred 60-point linear grid from 0.1 to 1.2.
  These are approximate plot readings. The paper used 100 replicas per
  temperature at L = 100 and reported :math:`T_c/J=0.79\pm0.04` for constrained
  and Langevin dynamics and :math:`0.86\pm0.02` for selfish dynamics.
  Finite size, warm-up, finite proposal width, time discretization and
  digitization all fall outside the SEM. This grid cannot resolve those
  critical temperatures independently.

How closely do the readings match the journal?
----------------------------------------------

We matched the 16 selected temperatures for each method directly to the
vertices in both panels on p. 1354. Across 48 pairs of readings, the largest
absolute differences from the journal curves were 0.0000485 in magnetization
and 0.000586 in specific heat (rounded up). This checks the transcription.
The differences do not measure how accurately the simulation reproduces the paper.

Figure 3 © The Author(s) 2026, Shi, Moessner, Alert and Bukov,
`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__. The comparison selects and rounds
points, redraws the curves with dashed lines and adds the StatPhys runs.
The authors' `data archive <https://doi.org/10.5281/zenodo.19427734>`__
is a separate source. No raw trajectories were inferred from the curves.
