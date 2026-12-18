从单步更新构建模拟
==================

下面用 4096 个相位组成一条周期链。每个位置受到左右邻居的非对称力矩，摩擦系数为 1，热浴能量为 0.5。每一步先用同一个旧构型计算全部力矩，再同步更新相位。

.. math::

   d\theta_i=[1.2\sin(\theta_{i-1}-\theta_i)
             +0.8\sin(\theta_{i+1}-\theta_i)]\,dt+dW_i .

:download:`下载完整脚本 <../../examples/custom_steps.py>` 。手写循环可以在每一步插入自己的物理规则。最后的 ``run`` 使用相同初始条件与随机种子，校验两种写法的终态和平均序参量。

.. literalinclude:: ../../examples/custom_steps.py
   :language: python
   :start-at: import numpy

如何替换组件
------------

* 用 ``sp.random.streams(8, seed=42)`` 为八个副本生成独立的随机数流。每个副本在循环外创建一次 ``sp.noise.Wiener`` 。
* ``step`` 使用方差为 ``dt`` 的维纳增量。``sp.solve`` 的 ``increments`` 可以传入同样的增量数组或提供 ``increment(dt, shape)`` 的对象。已有的 ``solve_vector(noise=...)`` 使用方差为 1 的标准正态样本。
* Itô 方程可以使用 ``EulerMaruyama`` ，Stratonovich 方程可以使用 ``Heun`` 。局域对角噪声的 Itô 方程还可以用 ``Milstein`` ，此时须提供 ``diffusion_dx`` 。
* 对向量状态，设 ``diagonal=False`` 可传入固定稠密或稀疏扩散矩阵。每列代表一个独立驱动。批量轨迹与随状态变化的矩阵见 :ref:`sp.solve_vector <api-solve_vector>` 。
* ``after_step(t, x)`` 在每一步结束时、观测之前运行。用 ``sp.operators.compose`` 串联更新。``sp.boundary.reflect`` 可处理多次越界的坐标反射，惯性碰撞还需要更新速度。
* 默认只保留终态和在线统计量。设置 ``store=True`` 后还会保留初态和每个 ``stride`` 的终点，初态不计入采样统计。序参量的平均值包含初始暂态。

新接口统一使用 ``(t, x)`` 。原有的 ``sp.sde`` 回调仍使用 ``(x, t)`` 。自定义积分器对象使用 NumPy。内置弹簧网络可以继续使用 :ref:`sp.coupled_langevin <api-coupled_langevin>` 的 C++ 后端。另见 :doc:`scaling` 。

在 CPU 上编译自定义方程
-----------------------

在仓库根目录运行 ``python -m pip install -e ".[jit]"`` 。默认后端仍是 NumPy。下面的周期链有 10 万个自由度，每个位置都受到双阱势和两个近邻的作用。取迁移率为 1、热浴能量为 0.5，噪声振幅就是 1。原有的力函数可以直接传给求解器。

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

首次调用时，Numba 将方程和积分循环编译为 CPU 机器码。同一进程再次使用相同函数和输入类型时可以复用。无需逐步调用 Python 时，求解器会在编译后的循环中直接推进到下一个采样点或终点。手写时间循环时也可以保留自己的噪声和边界规则，单步调用可能需要另一次编译。

.. code-block:: python

   method = sp.integrators.EulerMaruyama()
   bath = sp.noise.Wiener(42)
   x = x0.copy()
   for i in range(1_000):
       x = method.step(x, drift=force, diffusion=1., t=i*.001, dt=.001,
                       dW=bath.increment(.001, x.shape), backend="numba")
   np.testing.assert_allclose(x, result.final_x, rtol=1e-12, atol=1e-12)

扫描不同耦合强度
~~~~~~~~~~~~~~~~

编译器可能将全局变量和闭包里的值当作常数。把会变化的参数放到 ``args`` 元组里。所有可调用的系数函数都会收到同一组附加参数，包括 Milstein 的 ``diffusion_dx`` 。观测函数和 ``after_step`` 保持原来的参数形式。

.. code-block:: python

   def drift(t, x, coupling):
       return x - x**3 + coupling * sp.operators.periodic_laplacian(x)

   for coupling in (0.1, 0.2, 0.4):
       out = method.run(drift, 1., x0, args=(coupling,), dt=.001, steps=500,
                        seed=42, backend="numba")
       print(coupling, np.mean(out.final_x**2))

这里固定种子是为了在相同噪声下比较参数。独立副本应分别分配独立随机数流。建议由积分器生成噪声，避免在力函数内抽取随机数。

适用范围与核对方法
~~~~~~~~~~~~~~~~~~

* 力函数可以写成 Numba 支持的 NumPy 运算或显式循环。系数函数收到的状态数组只读。``sp.interactions.phase_ring`` 和 ``sp.operators.periodic_laplacian`` 支持在编译后的函数里指定格点轴。
* ``sp.solve`` 、``step`` 和 ``run`` 支持实数数组、对角噪声及 Euler、Heun、局域 Milstein。零维标量、矩阵扩散和自定义积分器对象请用 ``backend="numpy"`` 。不支持的编译操作会报错。
* 要加入惯性，可使用 ``sp.coupled_langevin(force, x0, mode="underdamped", dt=.001, steps=1000, backend="numba")`` 。力的形状须与状态相同。过阻尼和欠阻尼模式都能用 ``args`` 传入参数。
* 用相同增量或种子对照短时间路径。浮点舍入差异可能累积，长时间或混沌系统还应比较统计量。Python 观测函数、逐步边界处理和自定义噪声流都会影响加速比。

:download:`下载基准脚本 <../../examples/compiled_force.py>` 。在仓库根目录运行下列命令，脚本分别显示首次运行与预热后耗时，并对比相同种子下的终态。通过 ``--driver step`` 、``--driver overdamped`` 或 ``--driver underdamped`` 可测试其他入口。

.. code-block:: console

   $ python examples/compiled_force.py --sites 100000 --steps 1000 --repeats 3

:doc:`示例代码与文献出处 <sources>`
