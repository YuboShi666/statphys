Explore trajectories
====================

Change the model and seed to compare four colored position traces over
five time units. Each choice loads a simulation computed by StatPhys when
this guide was built. The vertical scale adjusts to each sample.

.. insert-PATHS

**Ring** shows four adjacent sites of one 4,096-site system. Purple, green,
orange and blue correspond to sites 0 through 3. Inertia produces smooth
position curves. All sites start at rest. The other three models show
four independent paths. Brownian motion spreads freely, Ornstein–Uhlenbeck
motion relaxes towards zero, and the Brownian bridge returns to zero
at the final time. Independent paths can look alike by chance. Use many
realizations to estimate cross-correlations.

Run the selected model
----------------------

Use the call printed under the graph in place of the default call below.
The plot displays positions rounded to five decimal places.

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. literalinclude:: ../../examples/paths.py

:download:`Download paths.py <../../examples/paths.py>`

:doc:`Example files and method references <sources>`
