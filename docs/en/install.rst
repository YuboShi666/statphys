Installation
============

.. only:: linux_bundle

   **Linux x86-64 with glibc 2.39 or newer**

   .. insert-LINUX-BUNDLE

   The ZIP includes five wheels for standard CPython 3.10–3.14 and the source
   distribution. Extract it, activate a clean environment and run these commands
   inside the extracted directory. Pip selects a compatible wheel and downloads
   NumPy and SciPy if needed.

   .. code-block:: console

      $ sha256sum -c SHA256SUMS
      $ python -m pip install "numpy>=1.23" "scipy>=1.10"
      $ python -m pip install --no-index --find-links=. --only-binary=statphys statphys

   For other systems follow the source installation below.

Use CPython 3.10–3.14 in a fresh environment with Git, Python development
headers and a C++17 compiler. This version includes
:doc:`constrained Monte Carlo </applications/glauber>`. Install the tagged
source with

.. insert-INSTALL

From the repository
-------------------

Use Python 3.10 or later, Python development headers and a C++17 compiler.
The documentation build uses Python 3.12. From the checkout root run

.. code-block:: console

   $ python -m venv .venv
   $ source .venv/bin/activate
   $ python -m pip install --upgrade pip
   $ python -m pip install -e ".[plot]"

In Windows PowerShell, use ``.venv\Scripts\Activate.ps1`` for activation.
On Linux with GCC set ``CC=gcc CXX=g++`` before the pip command if needed.
The plot extra installs Matplotlib. The base build uses NumPy and SciPy.
For optional CPU compilation of custom equations, install
``python -m pip install -e ".[plot,jit]"``. See :doc:`components` for
an example and a comparison with NumPy.

Verify the native extension
---------------------------

.. code-block:: console

   $ python tools/check_install.py
   $ python -m unittest discover -s tests

You should see version |release| and a successful C++/NumPy path comparison.
If the package or extension cannot be imported, check ``python -m pip show
statphys`` and rebuild the checkout in the active interpreter.

Compiler checklist
------------------

* Linux. Install the C++ compiler and development headers matching the
  interpreter. On Debian or Ubuntu the usual packages are ``g++`` and
  ``python3-dev``. If Python expects an unavailable Clang, run
  ``CC=gcc CXX=g++ python -m pip install ".[plot]"`` in the checkout.
* macOS. Install Xcode Command Line Tools with ``xcode-select --install``.
  Choose a Python interpreter matching the terminal architecture (Apple
  Silicon or Intel).
* Windows. Install the Visual Studio Build Tools with the Desktop development
  with C++ workload and Windows SDK. Use 64-bit CPython in an x64 developer
  shell. Run ``py -3.12 -m venv .venv`` to create a Python 3.12 environment.

For a prebuilt wheel, match the CPython minor version, operating system
and CPU architecture. Run ``python -m pip install ./filename.whl`` with
the actual filename, then ``python -m pip check``.
