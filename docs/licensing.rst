License and citation
====================

StatPhys code, examples and original documentation are distributed under
the MIT License. You may use, modify and redistribute them, including
commercially, under the terms below. Third-party materials retain their
own licenses.

Citing StatPhys
---------------

If you use StatPhys in research, please cite the version you used.
Academic citation is voluntary under the MIT License.

**Yubo Shi.** `StatPhys <https://github.com/YuboShi666/statphys>`__,
version |release|. Computer software.

:download:`Download the software citation (CITATION.cff) <../CITATION.cff>`

For reproducibility, report the commit or build identifier, backend and
random seeds. Include the integration step for continuous dynamics or
the proposal width, warm-up and sampling interval for Monte Carlo.

.. _citing-individual-methods:

Citing individual methods
-------------------------

Please credit the papers behind the algorithms, models and measurements
you use. If you use Hamiltonian embedding or the constrained Monte Carlo
method for non-reciprocal interactions, please also cite the following paper.

**Hamiltonian description of non-reciprocal interactions**

Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov.
*Nature Physics* **22**, 1350–1359 (2026).

`Journal article <https://doi.org/10.1038/s41567-026-03317-0>`__ ·
`arXiv <https://arxiv.org/abs/2505.05246>`__ ·
`Research data <https://doi.org/10.5281/zenodo.19427734>`__ ·
:download:`Download BibTeX <_data/Shi2026Hamiltonian.bib>`

.. literalinclude:: _data/Shi2026Hamiltonian.bib
   :language: bibtex

In the :doc:`vision-cone XY tutorial <applications/glauber>`,
:ref:`sp.cone_delta_energy <api-cone_delta_energy>` evaluates Eq. (6)
for one proposed move and :ref:`sp.constrained_glauber <api-constrained_glauber>`
applies the rule over many sweeps. The tutorial compares three update
rules with Fig. 3 and explains the limits of a smaller lattice.

MIT License
-----------

:download:`Download LICENSE <../LICENSE>`

.. literalinclude:: ../LICENSE
   :language: text

Third-party material
--------------------

* :download:`Native extension and dependency notices <../THIRD_PARTY_NOTICES.md>`
* :download:`Guide scripts, icons and search assets <_static/guide-notices.txt>`
* :download:`Inter font license <_static/fonts/inter-license.txt>`
* :download:`JetBrains Mono font license <_static/fonts/jetbrains-mono-license.txt>`

The research application pages identify the sources of published
measurements. Check the relevant source terms before reusing external data.

:download:`Research data sources and adaptations <DATA.md>`
