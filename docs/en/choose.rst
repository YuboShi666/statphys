Choose a solver
===============

First identify what changes in one step. A state holds all interacting
coordinates. A replica is another independent realization of that state.

Continuous states
-----------------

.. list-table::
   :header-rows: 1

   * - Physical question
     - Start with
     - Check
   * - Do springs couple many inertial particles?
     - :ref:`sp.coupled_langevin <api-coupled_langevin>`
     - Resolve the fastest normal mode and verify equipartition.
   * - Can you neglect momentum?
     - :ref:`sp.overdamped <api-overdamped>`
     - Check the short-time diffusion coefficient.
   * - Does the bath retain exponential memory?
     - :ref:`sp.generalized <api-generalized>`
     - Resolve both inertial and bath timescales.
   * - Do several coordinates share Wiener drivers?
     - :ref:`sp.solve_vector <api-solve_vector>`
     - Verify the increment covariance and any conservation law.
   * - Do particles self-propel?
     - :ref:`sp.active_particles <api-active_particles>`
     - Compare short and long lag displacements.

Discrete changes
----------------

For integer states and competing clocks, :ref:`sp.jump_process <api-jump_process>`
samples event times from the total hazard. For many frequent jumps,
:ref:`sp.tau_leap <api-tau_leap>` can group events. Halve the step and
check the distribution against a smaller exact run. Check all conserved totals.

To sample a stationary density without interpreting steps as physical time,
use :ref:`sp.metropolis_hastings <api-metropolis_hastings>`.
For an Ising magnet near criticality try :ref:`sp.sample_ising <api-sample_ising>`
with Wolff updates. See the :doc:`critical correlation check <../applications/wolff>`.

Validate and scale
------------------

#. Compare a small system with a solvable limit or a measured observable.
#. Repeat at half the step with equal physical duration and warm-up.
#. Vary the initial state. Estimate errors across independent replicas.
#. Move to :doc:`scaling` for sparse factors, online statistics and memory budgets.

For nonreciprocal forces, check the validity of equilibrium assumptions before
using detailed balance or a Boltzmann distribution.
