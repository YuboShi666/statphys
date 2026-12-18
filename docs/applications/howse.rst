From propulsion to diffusion
=============================

Howse et al., *Self-motile colloidal particles: from directed propulsion
to random walk* (2007). See
`Fig. 3 and Eq. (1), page 2 <https://arxiv.org/pdf/0706.4406#page=2>`__
and `the journal article <https://doi.org/10.1103/PhysRevLett.99.048102>`__.

Match the measured quantity
----------------------------

The paper fits a single projected trajectory with speed 3.1 µm/s,
translational diffusion 0.31 µm²/s and rotational time 3.9 s. Its
velocity correlation decays as :math:`\exp(-2t/\tau_R)`. The planar
active Brownian particle uses angular diffusivity :math:`2/\tau_R`
to match this second moment. This mapping does not reproduce the full
three-dimensional orientation process.

.. math::

   \mathrm{MSD}(t) = 4Dt + \frac{v^2\tau_R^2}{2}
        (2t/\tau_R + e^{-2t/\tau_R} - 1).

.. code-block:: python

   import numpy as np
   import statphys as sp

   LAGS = (1, 2, 4, 6, 8, 10)

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: colloid

.. code-block:: python

   print(colloid(42))

Compare the curves
-------------------

.. image:: ../_data/howse.png
   :alt: Simulated MSD and fitted law versus lag.

.. insert-howse

MSD values are in µm². The reference column evaluates Eq. (1) at the
reported fit parameters. At 10 s the simulation gives 312.26 ± 1.14,
about 0.7% below the prediction of 314.54. The black trajectory in Fig. 3
is a single measurement (approximately 336 at 10 s). Compare the ensemble
with the law before interpreting this difference. Lag times within each
batch share 2,048 trajectories, so the rows are correlated.

.. insert-BASIC
