Quickstart
==========

Start with one coupled system
-----------------------------

Take a periodic chain of unit masses, nearest-neighbor springs and a
harmonic trap at each site. Each coordinate receives an independent
thermal kick. The springs generate spatial correlations.

.. math::

   \dot x_i = v_i,\qquad
   dv_i = (x_{i-1}+x_{i+1}-3x_i-v_i)\,dt + \sqrt{2}\,dW_i .

Follow :doc:`install` first. Copy this block to simulate 4,096 oscillators.

.. code-block:: python

   import numpy as np
   import statphys as sp

   model = sp.SpringNetwork.ring(coupling=1., pinning=1.)
   r = sp.coupled_langevin(
       model, np.zeros(4096), mode="underdamped", temperature=1.,
       dt=.02, burn_in=500, steps=500, stride=50, seed=42,
       observables={"neighbor": lambda t, x, v: np.mean(x*np.roll(x, 1)),
                    "x2": lambda t, x, v: np.mean(x*x)},
   )
   print(r.moments["neighbor"].mean, r.moments["x2"].mean)

Output from one run

.. code-block:: text

   0.17489891251680598 0.450965079040493

The arguments select 500 warm-up steps, then 500 production steps of length
0.02. One observation every 50 steps gives ten correlated time samples.
The two returned numbers are the time-averaged nearest-neighbor product
and mean squared displacement from the origin.

Check the physics
-----------------

The stiffness eigenvalues are :math:`3-2\cos(2\pi p/N)`.
The equilibrium covariance is the inverse stiffness in these units.
In a long chain, the adjacent-site product approaches 0.17082 and the
on-site mean square approaches 0.44721. One run with the shown seed
gave 0.17490 and 0.45097. Use independent replicas to estimate uncertainty.

.. image:: ../_data/chain.png
   :alt: Coupled displacements shown over time.

Scale to one million coordinates
--------------------------------

.. code-block:: console

   $ python examples/coupled_chain.py --sites 1000000

A CPU pilot with |release| on an AMD EPYC 9V45 took 12.83 s in C++ and
14.64 s in NumPy for 1,000 updates. Positions and velocities agreed exactly
in this run. Setup, noise generation and sampling were included. This is a
single timing on one host. The full trajectory was never allocated.

.. tip::

   Change ``mode`` to ``"overdamped"`` to remove inertia. Supply a custom
   ``force(t, x)`` for nonlinear interactions. See :doc:`scaling` for
   directed networks, multiplicative noise and sparse jump dynamics.

:download:`Download the complete Python examples <../../examples/high_dimension.py>`


:ref:`sp.coupled_langevin <api-coupled_langevin>` · :doc:`choose`

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. insert-RING
