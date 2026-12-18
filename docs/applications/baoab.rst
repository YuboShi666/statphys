Thermal sampling of coupled modes
=================================

B. Leimkuhler and C. Matthews, *Robust and efficient configurational
molecular sampling via Langevin dynamics* (2013),
`Table I and Fig. 3 <https://arxiv.org/pdf/1304.3269#page=10>`__.

Check a harmonic restraint
---------------------------

Use the unit mass, spring constant, friction and inverse temperature
of Fig. 3. Table I predicts an exact stationary configurational second
moment :math:`1/(\beta K)=1` for stable BAOAB integration.
Our computational budget and the plotted quantity differ from Fig. 3.
Each replica uses 2,048 paths and measures every tenth step after 100
warm-up steps. The comparison is with the table's prediction.

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: oscillator

.. code-block:: python

   print(oscillator(.5, 42))

.. image:: ../_data/baoab.png
   :alt: Unit oscillator second moment against time step.

.. insert-baoab

Extend to 4,096 interacting sites
---------------------------------

The following is our extension of the paper's test. Diagonalizing the
pinned ring gives stiffnesses :math:`3-2\cos q`. The harmonic result
applies mode by mode. Their inverse average tends to :math:`1/\sqrt{5}`.
The fastest mode requires :math:`\Delta t<2/\sqrt{5}` for stability.
The equilibrium position check alone cannot validate velocity statistics,
time correlations or nonlinear forces.

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: ring

.. code-block:: python

   print(ring(.25, 42))

.. image:: ../_data/ring.png
   :alt: Spatial mean square compared with the long-ring prediction.

.. insert-ring

.. insert-BASIC
