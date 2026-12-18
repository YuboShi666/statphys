Critical Ising correlations
============================

U. Wolff, *Simulating the All-Order Strong Coupling Expansion I: Ising
Model Demo* (2008), `Table 1, column E(21) <https://arxiv.org/pdf/0808.3934v2#page=8>`__.

Match conventions
-----------------

On a periodic square lattice with unit coupling and zero field, the
critical inverse temperature is :math:`\log(1+\sqrt{2})/2`.
The paper reports the mean nearest-neighbor product. StatPhys returns
total energy, so divide by the negative number of undirected bonds,
:math:`-2L^2`. The paper uses graph sampling. This cross-check uses
single-cluster updates on spin configurations.

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: ising

.. code-block:: python

   print(ising(32, 42))

Compare simulations
-------------------

.. image:: ../_data/wolff.png
   :alt: Bond correlations for three periodic square lattices.

.. insert-wolff

Each replica discards 1,000 cluster flips and retains 6,000.
At L = 32, Wolff reports 0.7171 ± 0.0003 in Table 1. The StatPhys estimate
is 0.71601 ± 0.00049, within two combined standard errors. Agreement of
static averages does not imply identical autocorrelation times.

The comparison curve evaluates the critical energy of a finite torus
using the partition function of
`Ferdinand and Fisher (1969) <https://doi.org/10.1103/PhysRev.185.832>`__.
At criticality one of four sector products vanishes. Its zero mode
contributes the finite-size correction to the logarithmic derivative.
The other three products form the denominator. Compare the result with
direct enumeration for side lengths 2, 3 and 4 in the application tests.

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: critical_bond

.. insert-BASIC
