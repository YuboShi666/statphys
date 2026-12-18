快速入门
========

从耦合系统开始
--------------

取周期边界、单位质量、单位弹簧常数和单位温度。每个振子都有局域谐势，并和左右两个邻居连接。噪声相互独立，弹簧产生空间关联。

.. math::

   \dot x_i = v_i,\qquad
   dv_i=(x_{i-1}+x_{i+1}-3x_i-v_i)\,dt+\sqrt{2}\,dW_i.

先按 :doc:`install` 配置环境。复制下面整段代码，模拟 4096 个振子。

.. code-block:: python

   import numpy as np
   import statphys as sp

   model = sp.SpringNetwork.ring(coupling=1., pinning=1.)
   r = sp.coupled_langevin(
       model, np.zeros(4096), mode="underdamped", temperature=1.,
       dt=.02, burn_in=500, steps=500, stride=50, seed=42,
       observables={"neighbor": lambda t, x, v: np.mean(x*np.roll(x, 1)),
                    "x2": lambda t, x, v: np.mean(x*x)},
   )
   print(r.moments["neighbor"].mean, r.moments["x2"].mean)

一次运行的输出

.. code-block:: text

   0.17489891251680598 0.450965079040493

先预热 500 步，再正式演化 500 步，每 50 步在整个晶格上测量一次。默认只保存终态与在线统计量。十个时间采样点可能相关，估计误差时应使用独立副本。

核对结果
--------

返回值依次为近邻位移乘积与单点位移平方的平均值。长链平衡极限约为 0.17082 和 0.44721。本例一次运行得到 0.17490 和 0.45097。

.. image:: ../_data/chain.png
   :alt: 周期链上相邻振子的位移随时间的演化。

扩大到百万自由度
----------------

.. code-block:: console

   $ python examples/coupled_chain.py --sites 1000000

本次百万自由度、1000 步测试中，C++ 用时 12.83 秒，NumPy 用时 14.64 秒。同一随机种子下两者终态逐项相同。单次计时不代表其他硬件的运行速度。

请继续阅读 :doc:`scaling` 和 :doc:`applications` 。

:download:`下载完整 Python 示例 <../../examples/high_dimension.py>`


:ref:`sp.coupled_langevin <api-coupled_langevin>` · :doc:`choose`

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. insert-RING
