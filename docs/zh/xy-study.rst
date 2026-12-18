XY 系统还记得初态吗？
========================

磁化曲线看似平坦时，系统仍可能在缓慢弛豫。固定温度、物理时间和尺寸，分别从有序和无序初态出发。
这个 **StatPhys 原创教学实验** 在 16 × 16 周期方格上生成数据。模型参考
`Loos 等人（2023） <https://doi.org/10.1103/PhysRevLett.130.198301>`__ 。
参数、观测窗口和数值结果均由本教程给出。

从单个格点的力矩开始
----------------------

由观察者自身的自旋方向决定它能看见谁。右侧格点可以影响观察者，而反向作用可能不存在。
360° 对照组包含全部四个最近邻。视锥小于 360° 时，两条边界上的方向均不计入。
下面使用单位耦合，不加外场驱动。

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. code-block:: python

   import numpy as np
   import statphys as sp

.. literalinclude:: ../../examples/basic.py
   :pyobject: cone_torque

.. code-block:: python

   model = sp.NonreciprocalXY((16, 16), vision_angle=240)
   theta = model.initial_state("random", seed=4)
   np.testing.assert_allclose(cone_torque(theta, 240), model.torque(theta))

接着运行 :doc:`手写时间循环 </generated/zh/xy>` 。把其中两处 ``model.torque(theta)``
替换成 ``cone_torque(theta, model.vision_angle)`` ，即可修改邻居选择规则。
所有格点从同一个旧构型同步更新。计算路径概率比时，要保留角度折回前的真实位移。

对照两个观测窗口
------------------

:download:`下载 xy_study.py <../../examples/xy_study.py>` 后运行
``python xy_study.py`` 。八组条件各用六条独立轨迹，热能为 0.5，摩擦系数为 1。
丢弃最初两个时间单位，接下来每隔 0.1 采样，将数据分成两个长度为 2 的窗口。
步长减半时，更新次数加倍，实际物理时间不变。

.. literalinclude:: ../../examples/xy_study.py
   :language: python
   :start-at: import numpy

如何判断预热是否足够
----------------------

步长 0.005 时，第二个窗口从时刻 4 到 6。表中为六条独立轨迹的均值和一个标准误。
涡旋密度按每个格点对应的元胞绕数绝对值计算。

.. list-table::
   :header-rows: 1

   * - 视锥
     - 初态
     - 磁化
     - 涡旋密度
   * - 240°
     - 有序
     - 0.779 ± 0.008
     - 0.0022 ± 0.0007
   * - 240°
     - 无序
     - 0.267 ± 0.040
     - 0.0796 ± 0.0056
   * - 360°
     - 有序
     - 0.877 ± 0.004
     - 0.0000 ± 0.0000
   * - 360°
     - 无序
     - 0.369 ± 0.064
     - 0.0225 ± 0.0024

初态影响依然明显。六条短轨迹均未观测到涡旋也无法确定平衡密度的上限。
程序的 change 列先在同一条轨迹上用后窗均值减去前窗均值，
再把六个配对差值的样本标准差除以 √6 得到标准误。
不同步长和初态之间使用独立样本。误差条均不包含步长偏差和预热不足的影响。

程序将欧拉步正反向路径概率比取对数，按格点数和时间归一化，以玻尔兹曼常数为单位。
理论背景见 `路径概率与不可逆性 <https://doi.org/10.1023/A:1004589714161>`__ 。
360° 对照组在连续时间平衡极限的熵产生率为零，短时估计可以为正或负。
延长预热和观测窗口，检查初态依赖与窗口漂移，再减小步长，最后才讨论稳态熵产生。
各方法出处见 :doc:`sources` 。
