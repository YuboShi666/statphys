High-dimensional simulations
====================================

Count sites and components within one state separately from the number of independent replicas. The examples below share these imports.

.. code-block:: python

   import numpy as np
   from scipy import sparse
   import statphys as sp

Sparse directed networks
------------------------------------------------

Each row of the spring matrix defines incoming influences on a site. Reversing W changes which site feels a force. For N sites and d components the cost per step is proportional to d times the sum of sites and nonzero links. The same edges act separately on each component. This example evolves 30,000 coordinates. Only ten scalar measurements are stored.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: network

.. code-block:: python

   print(network())

Nonlinear fields with memory
------------------------------------------------

The callback receives the entire array. The exponential bath introduces one auxiliary force per coordinate. With stride=50 the output contains three snapshots, including the initial frame. Resolve the shortest memory and oscillation times before reducing output frequency.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: field

.. code-block:: python

   print(field())

Multiplicative noise
------------------------------------------------

A diagonal noise amplitude costs one number per coordinate. Coupling resides in the drift. Output axes are time, replica and site. Euler uses the Itô convention. Heun uses Stratonovich coefficients.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: diagonal_sde

Milstein adds a local Itô correction. Each noise amplitude here depends only on the coordinate it drives. Supply its derivative and use independent drivers. For cross-dependent amplitudes use Euler or a suitable higher-order solver.

.. code-block:: python

   print(diagonal_sde())

Noise shared by neighbors
------------------------------------------------

A constant sparse diffusion matrix B maps independent drivers onto sites. Here every column sums to zero. Both deterministic and stochastic increments conserve the sum of the field. A dense driver_cov would require quadratic storage and a matrix factorization.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: correlated_sde

.. code-block:: python

   print(correlated_sde())

Online Monte Carlo averages
------------------------------------------------

The sampler evaluates the joint log density of the full configuration. Disabling storage keeps the last state, acceptance fraction and online moments. Inspect mixing with smaller stored pilots and independent starts. The short example only checks data flow. A global random walk can mix slowly as dimension increases.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: monte_carlo

.. code-block:: python

   print(monte_carlo())

Sparse integer jumps
------------------------------------------------

Use one row per channel in an integer CSR or CSC change matrix. The output contains exactly one million units. Tau-leaping freezes rates over each step. Reduce dt if a step crosses the state boundary.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: jumps

.. code-block:: python

   print(jumps())

Exact events without a trajectory
----------------------------------

The direct Gillespie clock scans all rates per event. Use a sparse change matrix and disable storage to keep the final state and residence-weighted means. This example moves 10,000 units. Both totals must remain 10,000. Memory is bounded in the number of events. Runtime still grows with the number of channels and events.

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: exact_jumps

.. code-block:: python

   print(exact_jumps())

Memory budget
------------------------

One million doubles take 7.63 MiB. A single dense square matrix at that
dimension takes 7.28 TiB. Choose a stencil or sparse representation
before selecting a parallel backend. Use saved frames sparingly.

* ``coupled_langevin`` stores positions, optional velocities, force scratch
  space and a bounded batch of thermal kicks. The default batch holds at
  most about one million doubles or one complete noise frame, whichever
  is larger. Scalar callbacks receive borrowed read-only views.
* ``overdamped``, ``underdamped``, ``generalized`` and ``solve_langevin``
  can return sparse-in-time snapshots. The stride changes observation
  frequency only. ``fast_langevin`` evolves independent coordinates.
* ``solve_vector`` supports constant sparse and diagonal diffusion.
  ``linear_sde`` uses dense matrix operations and can store a full
  covariance per time point even with ``store=False``.
* Arbitrary memory kernels retain time history. Full jump paths retain
  events unless storage is disabled. Matrix-valued friction, long-range hydrodynamic interactions
  and distributed domain decomposition are outside this release.

:download:`Download the examples <../../examples/high_dimension.py>`

:doc:`Example files and method references <sources>`
