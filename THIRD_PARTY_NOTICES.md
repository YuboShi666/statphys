# Third-party notices

StatPhys distributes its original software under the MIT License. The notices below apply to the indicated components. Each third party retains its own copyrights and license terms.

## Native extension

The StatPhys C++ extension uses [pybind11](https://github.com/pybind/pybind11) headers. The following BSD 3-Clause notice applies to pybind11.

```text
Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Please also refer to the file .github/CONTRIBUTING.md, which clarifies licensing of
external contributions to this project including patches, pull requests, etc.
```

## Documentation and research material

The documentation sources include Inter and JetBrains Mono under the SIL Open Font License 1.1. Keep the corresponding notices with the fonts. In the repository they are in `docs/_static/fonts/inter-license.txt` and `docs/_static/fonts/jetbrains-mono-license.txt`. In the built guide they are in `_static/fonts/`.

The generated guide includes assets from Sphinx, Snowball, sphinx-copybutton, clipboard.js and Tabler Icons. See `_static/guide-notices.txt` in the guide for the license texts. Wheels do not contain the guide or fonts.

The research examples identify the publications behind their equations and reference measurements. The StatPhys license covers original implementations and documentation. It does not grant rights to the cited publications or third-party material, including digitized reference data. See the individual study pages for provenance.

## Separately installed dependencies

NumPy and SciPy are installed separately. Optional integrations use additional packages listed in `pyproject.toml`. These packages and their underlying numerical libraries retain their own terms. Check the particular versions and any linked runtimes when redistributing a complete environment.

## Scientific comparisons

The numerical comparisons with Howse et al. and Wolff use independently
evaluated formulas and StatPhys simulation results. The XY example includes
selected approximate readings from Yu-Bo Shi, Roderich Moessner,
Ricard Alert and Marin Bukov, [Hamiltonian description of non-reciprocal interactions](https://doi.org/10.1038/s41567-026-03317-0),
*Nature Physics* **22**, 1350–1359 (2026),
[Fig. 3](https://www.nature.com/articles/s41567-026-03317-0/figures/3), © The Author(s) 2026,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Points read from
[arXiv v5](https://arxiv.org/abs/2505.05246v5) were checked against the journal
curves, rounded and redrawn as dashed lines alongside new simulations.
The [research data archive](https://doi.org/10.5281/zenodo.19427734)
and the original figure files are not included. See `docs/DATA.md`
in the source distribution for per-file provenance and the journal cross-check.
