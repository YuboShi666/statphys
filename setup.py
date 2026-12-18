import os
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

sources = sorted(p.as_posix() for p in Path("src/statphys/backends/cpp").glob("*.cpp"))
flags = ["/O2"] if sys.platform == "win32" else ["-O3"]
link = []
if os.getenv("STATPHYS_OPENMP") == "1":
    if sys.platform == "win32":
        flags.append("/openmp")
    else:
        flags.append("-fopenmp")
        link.append("-fopenmp")

setup(ext_modules=[Pybind11Extension(
    "statphys._native", sources, cxx_std=17,
    extra_compile_args=flags, extra_link_args=link,
)])
