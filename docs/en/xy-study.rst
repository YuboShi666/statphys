Does the XY lattice remember its start?
==========================================

A steady magnetization trace can hide slow relaxation. Compare ordered and
random initial states at the same temperature, physical time and system size.
This **StatPhys teaching experiment** generates its own data on a periodic
16 × 16 lattice. The model is motivated by
`Loos et al. (2023) <https://doi.org/10.1103/PhysRevLett.130.198301>`__.
The grid, clock and measurements below are choices made for this guide.

Build the torque at one site
-----------------------------

The angle at the observing site selects its neighbors. A site on the right
can influence the observer even if the reverse bond is absent. Count
all four neighbors in the 360° control. For a narrower cone the two boundary
directions are excluded. Use this block with a static cone and unit coupling.

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/basic.py
   :pyobject: cone_torque

.. code-block:: python

   model = sp.NonreciprocalXY((16, 16), vision_angle=240)
   theta = model.initial_state("random", seed=4)
   np.testing.assert_allclose(cone_torque(theta, 240), model.torque(theta))

Continue with the :doc:`explicit time loop </generated/en/xy>`. Replace both
``model.torque(theta)`` calls with ``cone_torque(theta, model.vision_angle)``
to change which neighbors interact. Advance the whole lattice synchronously.
Keep the actual angular increment before folding the new angle into one turn.

Compare two observation windows
--------------------------------

:download:`Download xy_study.py <../../examples/xy_study.py>` and run
``python xy_study.py``. Each of eight conditions gets six independent
trajectories. Set the thermal energy to 0.5 and friction to one. Discard
two time units, then collect two windows of length two at spacing 0.1.
Halving the step doubles the number of updates and preserves physical time.

.. literalinclude:: ../../examples/xy_study.py
   :language: python
   :start-at: import numpy

Interpret the output
--------------------

For step 0.005 the final window, from time 4 to 6, gives these illustrative
means and one standard error across six independent runs. Here the density
counts absolute plaquette charges per site.

.. list-table::
   :header-rows: 1

   * - Cone
     - Start
     - Magnetization
     - Vortex density
   * - 240°
     - Ordered
     - 0.779 ± 0.008
     - 0.0022 ± 0.0007
   * - 240°
     - Random
     - 0.267 ± 0.040
     - 0.0796 ± 0.0056
   * - 360°
     - Ordered
     - 0.877 ± 0.004
     - 0.0000 ± 0.0000
   * - 360°
     - Random
     - 0.369 ± 0.064
     - 0.0225 ± 0.0024

The initial state still matters. Zero observed vortices in six short runs
does not bound the equilibrium density. The change column uses the late
minus early mean **within each trajectory**. Divide the sample deviation of
those paired differences by √6. Comparisons across steps or starts use
independent groups. Neither error bar captures discretization or warm-up bias.

The path estimate averages the Euler forward/reverse log ratio per site and
unit time in units of the Boltzmann constant. See the
`path-probability framework <https://doi.org/10.1023/A:1004589714161>`__.
For the 360° control the equilibrium continuous-time rate vanishes. A transient
estimate can have either sign. Extend the warm-up and observation windows,
check start dependence and drift, then refine the time step before interpreting
a steady-state rate. See :doc:`sources` for the method references.
