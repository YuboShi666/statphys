安装与验证
==========

.. only:: linux_bundle

   **Linux x86-64，glibc 2.39 或更新版本**

   .. insert-LINUX-BUNDLE

   压缩包内有适配标准 CPython 3.10–3.14 的五个 wheel 和源码包。解压后，激活新环境并在解压目录运行以下命令。pip 会选择兼容的安装包，必要时下载 NumPy 和 SciPy。

   .. code-block:: console

      $ sha256sum -c SHA256SUMS
      $ python -m pip install "numpy>=1.23" "scipy>=1.10"
      $ python -m pip install --no-index --find-links=. --only-binary=statphys statphys

   其他平台请按照下文从源码安装。

请在独立环境中使用 CPython 3.10–3.14、Git、Python 开发头文件和支持 C++17 的编译器。
本版本已包含 :doc:`约束蒙特卡洛 <glauber>` 。从 GitHub 安装 |release| 对应的源码

.. insert-INSTALL

在仓库根目录运行以下命令。库支持 Python 3.10 及以上版本，构建文档建议使用 Python 3.12。

.. code-block:: console

   $ python -m venv .venv
   $ source .venv/bin/activate
   $ python -m pip install -e ".[plot]"
   $ python tools/check_install.py

Windows PowerShell 下请使用 ``.venv\Scripts\Activate.ps1`` 激活环境。最后一行会检查 C++ 与 NumPy 后端的数值一致性。

如需在 CPU 上编译自定义方程，运行 ``python -m pip install -e ".[plot,jit]"`` 。用法和基准测试见 :doc:`components` 。

编译器与平台
------------

* Linux 请安装 C++ 编译器及对应 Python 的开发头文件。Debian 和 Ubuntu 通常使用
  ``g++`` 和 ``python3-dev`` 。若默认找不到 Clang，可在源码根目录运行
  ``CC=gcc CXX=g++ python -m pip install ".[plot]"`` 。
* macOS 可运行 ``xcode-select --install`` 安装命令行工具。应检查 Python 与终端的
  架构是否一致，尤其是 Apple Silicon 和 Intel 的区别。
* Windows 请安装 Visual Studio Build Tools，选择使用 C++ 的桌面开发工作负载和
  Windows SDK。建议使用 x64 开发者终端和 64 位 CPython。

若已有 wheel，需确认 Python 次版本、操作系统和处理器架构匹配。把
``python -m pip install ./filename.whl`` 中的文件名替换为实际文件名，
安装后运行 ``python -m pip check`` 。
