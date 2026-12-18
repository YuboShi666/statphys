Build this documentation
========================

The entire documentation site lives in this repository. From its root,
use Python 3.12 and run the following commands in a virtual environment.

.. code-block:: console

   $ python -m pip install -e ".[plot]" -r docs/requirements.txt
   $ python -m sphinx -W --keep-going -E -b html docs docs/_build/html
   $ python tools/check_docs.py
   $ python tools/check_examples.py
   $ python -m http.server 8000 --directory docs/_build/html --bind 127.0.0.1

Open http://127.0.0.1:8000/en/quickstart.html for the English guide or
http://127.0.0.1:8000/zh/quickstart.html for the Chinese guide.
Use Ctrl+C to stop the server. Equations use native MathML in a modern browser.
The build needs the matching package and the local CSV files. It does
not fetch articles or rerun research simulations.

The version comes from ``pyproject.toml``. Update the shared example code
in ``examples/high_dimension.py``, tutorials in ``docs/_data/recipes.json``
and reference comparisons in ``examples/paper_applications.py``.
The API and atlas pages are assembled at build time. The generated site
includes a local search index and a ``.nojekyll`` file. No hosting account
or publication step is required.


Maintain the guide
------------------

Edit the theme in ``docs/_templates/layout.html`` and ``docs/_static/``.
The gallery renders short simulations from ``examples/gallery.py`` during
the build. The thermal surface shows a complete chain at each saved time.
The Ising and XY thumbnails show central strips of the simulated square lattices.
Download the example to plot the full configurations.

The :doc:`example directory <en/recipes>` and sidebar share the topic, route
and search metadata in ``docs/_support/showcase.py``. Preview charts in
``docs/_support/figures.py`` use short runs, analytical curves or the checked-in
comparison data. Each preview is scaled independently. Open the linked lesson
for parameters, units and uncertainty. The build generates separate solver and
basic Python downloads from the same source as the code blocks. The example
check compares both languages and the downloads before executing the code.

The build creates disposable sources under ``docs/generated/``. The public
Python signatures and docstrings supply the API pages. Add extended notes
to ``docs/_support/content.py`` and update the corresponding example when
the calling convention changes. Commit the source files only.
The local guide supports the slash key for quick search. The search dialog
also links to full-text search.

To refresh the paper comparisons deliberately, run the application script
with ``--out docs/_data`` and review the new estimates before committing.
