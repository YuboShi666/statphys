Build your own time loop
========================

A ring of phases gives a simple test for a custom interaction. At site
:math:`i`, the two neighboring phases exert unequal torques. With unit
friction and :math:`k_B T=0.5` the equation is

.. math::

   d\theta_i = [1.2\sin(\theta_{i-1}-\theta_i)
              +0.8\sin(\theta_{i+1}-\theta_i)]\,dt + dW_i .

Each site has its own independent Wiener increment. All sites advance from
the same old configuration. The state has shape ``(4096,)`` for a single ring.

Write the update explicitly
---------------------------

:download:`Download the complete script <../../examples/custom_steps.py>`.
The first loop lets you change the state after each step. The final call to
``run`` repeats the same simulation with a fresh stream from the same seed.

.. literalinclude:: ../../examples/custom_steps.py
   :language: python
   :start-at: import numpy

The two calculations should agree exactly on the terminal angles. The order
parameter :math:`|\sum_j e^{i\theta_j}|/N` equals one for a perfectly aligned
ring. The measured mean includes the transient from the initial random state.

Choose the components
---------------------

* ``sp.random.streams(8, seed=42)`` creates independent generators for eight
  replicas. Reuse one ``sp.noise.Wiener`` instance throughout each run.
* ``step`` accepts an already scaled increment with variance ``dt``.
  ``sp.solve`` accepts the same increments in an array with a leading time
  axis, or a stream implementing ``increment(dt, shape)``. The older
  ``solve_vector(noise=...)`` expects unit-variance normals.
* Use ``EulerMaruyama`` for Itô drift and ``Heun`` for Stratonovich drift.
  Heun reuses the increment for both evaluations. ``Milstein`` requires local
  diagonal Itô noise and its componentwise derivative ``diffusion_dx``.
* Pass ``diagonal=False`` for a constant dense or sparse diffusion matrix on a
  vector state. Its columns count independent drivers. Use
  :ref:`sp.solve_vector <api-solve_vector>` for batched, state-dependent matrices.
* ``after_step(t, x)`` sees every endpoint before measurement, including steps
  between samples. Use ``sp.operators.compose`` to apply several updates in
  order. ``sp.boundary.reflect`` folds positions across multiple walls.
  Inertial collisions also need a velocity rule.
* ``store=False`` retains only the last state and online scalar moments.
  ``store=True`` saves the initial state and every stride endpoint.
  Only the endpoints enter the moments. Reduce the sampling rate by setting
  ``stride`` to a divisor of ``steps``.

Extending a solver
------------------

The new :ref:`sp.solve <api-solve>` entry point accepts a method name or an
object with ``step(x, *, t, dt, dW, drift, diffusion, diagonal, diffusion_dx)``.
Return a finite state of the same shape. Coefficients and observers use
``(t, x)``. Existing ``sp.sde`` callbacks keep their ``(x, t)`` order.
Use explicit loops when the number of coordinates changes.

Custom step objects use NumPy on the host. The compiled spring kernel remains
available through :ref:`sp.coupled_langevin <api-coupled_langevin>`, and
:ref:`sp.Langevin <api--langevin>` advances the dedicated XY lattices.
See :doc:`scaling` for memory and performance trade-offs.

Compile your equation on the CPU
--------------------------------

Install the optional compiler from the repository root with
``python -m pip install -e ".[jit]"``. NumPy remains the default. To try the
compiler, keep the same function and add ``backend="numba"``. This example
uses a double-well potential at each of 100,000 sites. The two rolled arrays
give its neighbors on one periodic chain. Unit mobility and
:math:`k_B T=0.5` give a noise amplitude of one.

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/compiled_force.py
   :pyobject: force

.. code-block:: python

   x0 = np.zeros(100_000)
   result = sp.solve(force, 1., x0, dt=.001, steps=1_000, seed=42,
                     backend="numba")
   print(result.backend, result.final_x.shape)

The compiler generates native CPU code on the first call. Reuse the same
function for repeated runs. The integrator evolves the array until the next
sampling or Python callback. With no hooks or measurements it can execute
the entire loop in compiled code and retain only the current state and scratch
arrays. For a manual loop, keep the same ``dW`` and select the backend on
each step. The first step can trigger a separate compilation.

.. code-block:: python

   method = sp.integrators.EulerMaruyama()
   bath = sp.noise.Wiener(42)
   x = x0.copy()
   for i in range(1_000):
       x = method.step(x, drift=force, diffusion=1., t=i*.001, dt=.001,
                       dW=bath.increment(.001, x.shape), backend="numba")
   np.testing.assert_allclose(x, result.final_x, rtol=1e-12, atol=1e-12)

Change parameters between runs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Numba can treat globals and closure values as compile-time constants. Use
``args`` to vary model parameters. Every callable coefficient, including
``diffusion_dx`` for Milstein, receives the same extra arguments. Observers
and ``after_step`` keep their existing signatures.

.. code-block:: python

   def drift(t, x, coupling):
       return x - x**3 + coupling * sp.operators.periodic_laplacian(x)

   for coupling in (0.1, 0.2, 0.4):
       out = method.run(drift, 1., x0, args=(coupling,), dt=.001, steps=500,
                        seed=42, backend="numba")
       print(coupling, np.mean(out.final_x**2))

Reusing the seed pairs the noise across this comparison. For independent
replicas give each worker its own random stream. Avoid drawing random
numbers inside the compiled force.

Supported operations and checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Use pure numerical Python functions with Numba-supported NumPy operations
  or explicit loops. The state is read-only inside the coefficients.
  ``sp.interactions.phase_ring`` and ``sp.operators.periodic_laplacian``
  support an explicit site axis in compiled equations.
* ``sp.solve``, ``step`` and ``run`` support real arrays with diagonal noise
  for Euler, Heun and local Milstein. Use ``backend="numpy"`` for a zero-dimensional
  state, matrix diffusion or a user-defined step object. Unsupported compilation
  raises an error. The compiler does not silently change the backend.
* ``sp.coupled_langevin(force, x0, mode="underdamped", dt=.001, steps=1000,
  backend="numba")`` compiles a force returning the full state shape. Both
  overdamped and inertial motion support ``args``. Built-in springs retain
  their C++ path under ``backend="auto"``.
* Compare short trajectories at identical increments or seeds first. Floating-point
  rounding can differ. Check ensemble statistics for chaotic or long runs.
  Python observers, endpoint hooks and custom noise streams can limit speedup.

:download:`Download the timing script <../../examples/compiled_force.py>`.
From a checkout, run the following command. The script reports first-call time
separately and checks each final position against the same seeded calculation.
Use ``--driver step``, ``--driver overdamped`` or ``--driver underdamped``
to time the other paths.

.. code-block:: console

   $ python examples/compiled_force.py --sites 100000 --steps 1000 --repeats 3

:doc:`Example files and method references <sources>`
