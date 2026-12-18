Precision of a molecular motor
================================

A. C. Barato and U. Seifert, *Thermodynamic Uncertainty Relation for
Biomolecular Processes* (2015),
`Eqs. (18)–(22) <https://arxiv.org/pdf/1502.05944v2#page=3>`__.

Count turns on a cycle
-----------------------

Use a classical motor with N internal states, clockwise rate 2 and
reverse rate 1, in inverse time units. An edge contributes a signed
fraction :math:`1/N` of a turn. Counting fractional turns removes the
endpoint correction associated with one marked edge. The total rates
are constant, so the two counts are independent Poisson variables.

.. math::

   \mathcal A=N\log 2,\qquad F=\mathrm{Var}(X)/\langle X\rangle
        =\frac{1}{N}\coth\left(\frac{\mathcal A}{2N}\right)=\frac{3}{N}.

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/paper_applications.py
   :pyobject: motor

.. code-block:: python

   print(motor(4, 42))

Test the equality case
----------------------

.. image:: ../_data/barato.png
   :alt: Fano factors at four cycle lengths.

.. insert-barato

These reference numbers evaluate the paper's uniform-rate bound with
our choice of rates. Each estimate is the mean of 16 variance-to-mean
ratios from 4,096 paths per batch. The ratio estimator can have
finite-sample bias. The example tests a solvable single cycle. It does
not fit measured kinetics or reproduce the multicycle scatter plot.

.. insert-BASIC
