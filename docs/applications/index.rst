Applications
============

What can a simulation reproduce?
---------------------------------

Each case starts with an observable and a specific table, curve or
equation. Start with :doc:`glauber` for the three vision-cone dynamics,
the two-layer Hamiltonian and the comparison with Shi et al., Fig. 3.
That study has its own script, data and error conventions.

For the four other studies, download :download:`the script <../../examples/paper_applications.py>`,
:download:`the results <../_data/comparison.csv>` and
:download:`the independent estimates <../_data/replicas.csv>`.

.. toctree::
   :maxdepth: 1

   glauber
   howse
   wolff
   barato
   baoab

Reproduce the tables
---------------------

Install the plotting extra, then run from the folder containing ``examples/``.

.. code-block:: console

   $ python examples/paper_applications.py --out comparisons

Each function in the four-study script uses ``import numpy as np`` and ``import statphys as sp``.
Each row averages 16 independent batches generated from seed 40617.
The SEM is their sample standard deviation divided by four.
Reported differences are StatPhys minus the indicated reference.
SEM captures Monte Carlo variability. It excludes discretization, parameter
uncertainty, digitization and errors in the physical model. The checked-in
data use CPython 3.12 on Linux. Reproducibility of individual random draws
can depend on the C++ standard library and NumPy version.
