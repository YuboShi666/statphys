非互易 XY 模型的约束蒙特卡洛
=================================

一个自旋转动时，邻居可能刚好进出视锥。此时怎样定义接受概率，才能让单自旋随机更新得到接近朗之万动力学的磁化？下面在同一周期方格上比较三种算法。

方法来自 Yu-Bo Shi, Roderich Moessner, Ricard Alert and Marin Bukov,
`Hamiltonian description of non-reciprocal interactions <https://doi.org/10.1038/s41567-026-03317-0>`__ ，
*Nature Physics* **22** ，1350–1359（2026）的式（6）和
`图 3 <https://www.nature.com/articles/s41567-026-03317-0/figures/3>`__ 。更新规则还可参阅
`预印本第 5 版 <https://arxiv.org/abs/2505.05246v5>`__ 补充材料式（S.167–168）。

:ref:`引用约束蒙特卡洛方法 <citing-individual-methods>` ·
:download:`下载 BibTeX <../_data/Shi2026Hamiltonian.bib>` ·
`论文数据 <https://doi.org/10.5281/zenodo.19427734>`__

.. image:: ../_data/glauber.png
   :alt: 三种动力学的磁化和有向能量涨落。温度接近 0.79 时，自利能量更新保留更多有序性。

带标记的实线是 **StatPhys 新模拟的 L = 20 结果** 。虚线连接论文图 3 中 L = 100 的部分读图点。误差棒表示观测窗口内磁化的标准差。自利规则最低温点采用下文说明的延长预热。

调用原生采样器
----------------

先按 :doc:`安装说明 <install>` 安装当前源码。论文给出的是半开角 :math:`\Psi=0.85\pi` ，所以 :ref:`sp.constrained_glauber <api-constrained_glauber>` 配套的模型使用 **306 度全开角** 。单次转角的半宽用弧度表示，取 :math:`J=k_B=1` 。

.. code-block:: python

   import statphys as sp

   model = sp.NonreciprocalXY((20, 20), vision_angle=306)
   run = sp.constrained_glauber(model, .79, sweeps=1000, burn_in=500,
                                stride=10, delta=.1, seed=42)
   print(run.t[[0, -1]], run.moments["magnetization"].mean)

在这张格子上，每轮有放回地均匀选点 400 次。预热后共记录 100 个点，时间从第 510 轮到第 1,500 轮。上面的短程序用来熟悉接口，下方的对照采用更长的模拟。C++ 每次尝试只检查四条出边，每个格点只存一个自旋角，记录观测量时才遍历全格。

改用 :ref:`sp.cone_monte_carlo <api-cone_monte_carlo>` 时，将生产、预热、记录间隔三个计数都乘以格点数，传入 ``rule="constrained", diff_max=.1`` 。旧规则 ``"averaged"`` 在相同半宽下给出完全一样的更新，默认半宽为 :math:`\pi/11` 。在小转角和单位摩擦下，一轮约束更新约对应 :math:`\Delta^2/(12T)` 个朗之万时间单位。这是最低阶近似，两种算法的逐步轨迹通常不同。

为何要交叉计算能量
--------------------

辅助自旋与真实自旋反向，满足 :math:`\varphi_i=\theta_i+\pi` 。任选一个真实自旋，在 :math:`[-\Delta,\Delta]` 均匀抽取转角。分别用新真实层配旧镜像层、旧真实层配新镜像层，再求能量差。

.. math::

   \Delta E = \tfrac12 [H(\theta',\varphi)-H(\theta,\varphi')], \qquad
   p = \frac{1}{1+\exp(\Delta E/T)}.

若先在两个端点分别代入各自的镜像约束，两项哈密顿量都会消为零，每次都以 1/2 的概率接受。交叉计算后再消去辅助自由度，得到局域形式

.. math::

   \Delta E = \sum_j \frac{J_{ij}(\theta_i')+J_{ij}(\theta_i)}{2}
   [\cos(\theta_i-\theta_j)-\cos(\theta_i'-\theta_j)].

当一条出边从关闭变为开启时，这一步只取开启权重的一半。自利能量规则（selfish）直接计算出边能量的变化，包含开关变化。完整能量规则（joint）还要加上入边的变化。全开角为 360 度且耦合均匀时，约束规则回到每条键只算一次的普通 XY 能量差。

用基础代码实现更新
--------------------

先在小格子上显式计算双层哈密顿量，再用 :ref:`sp.cone_delta_energy <api-cone_delta_energy>` 替换能量增量函数。两次 Python 循环使用相同的随机数，提议参数都是以弧度表示的绝对角度。完整 C++ 采样器使用另一套随机数流。全开角小于 360 度时，StatPhys 将恰好落在硬视锥边界的方向排除在外。

.. raw:: html

   <div class="code-target" id="example-basic"></div>

.. insert-MIRROR

逐项对照论文图 3
--------------------

在 :math:`T/J\approx0.7898` 处比较磁化模长与能量涨落 :math:`C_v=\mathrm{Var}(H_{SS})/(L T)^2` 。按论文式（3）使用 ``directed_energy`` 总量，无需除以二。非平衡时该统计量未必等于热力学响应。

.. list-table::
   :header-rows: 1

   * - 方法
     - 磁化 ± 标准误
     - 原图磁化
     - 模拟 Cᵥ
     - 原图 Cᵥ
   * - 约束
     - 0.6844 ± 0.0084
     - 0.4361
     - 4.008
     - 7.475
   * - 朗之万
     - 0.6620 ± 0.0111
     - 0.4020
     - 5.003
     - 7.536
   * - 自利
     - 0.7926 ± 0.0025
     - 0.7865
     - 7.587
     - 8.939

这个温度下，约束规则与朗之万的平均磁化相差 0.0224，自利规则与朗之万相差 0.1306。小系统中前两者的磁化均明显高于论文大系统的值。约束规则在 T/J ≈ 0.8271 的观测窗内仍有 +0.0427 ± 0.0170 的漂移（副本标准误）。这些有限时间结果只能比较趋势。

预热时间对结果有多大影响？
------------------------------

.. image:: ../_data/glauber_warmup.png
   :alt: 自利能量规则中，8 个副本有 3 个从约 0.75 上升到 0.98，合并能量涨落从 41.74 降至 0.849。

左图每条线连接同一种子的两个观测窗口。为了让重合的点可见，横坐标略有错开。右图合并所有快照计算涨落，其中也包含不同轨迹均值之间的差异。两条虚线取自论文图 3 的同一温度。

在 T/J ≈ 0.2864 处，自利规则预热 10,000 轮后，8 条轨迹中有 3 条平均磁化约为 0.75，其余约为 0.98。混合两组使能量涨落达到 41.74。用相同种子将预热延长到 100,000 轮，仍只观察接下来的 10,000 轮，得到磁化 0.9841、能量涨落 0.849（原图约 0.9840、0.890）。温度扫描图中仅这个点使用长预热。两份 CSV 都保留了 ``baseline`` 与 ``long`` 两个窗口，两者共享随机数流，不能作为独立样本。

**尺寸效应。** 上述变化发生在同一个 L = 20 的系统尺寸下，说明低温结果对预热很敏感。临界区域与论文 L = 100 曲线的差异可能还包含有限尺寸效应。要区分两者，需要在多个尺寸上分别延长观测窗口并检查收敛。

复现实验
----------

:download:`constrained_glauber.py <../../examples/constrained_glauber.py>` ·
:download:`basic.py <../../examples/basic.py>` ·
:download:`glauber.csv <../_data/glauber.csv>` ·
:download:`glauber_replicas.csv <../_data/glauber_replicas.csv>` ·
:download:`glauber_fig3.csv <../_data/glauber_fig3.csv>`

第一条命令快速试跑。第二条运行 384 条轨迹并做 8 次预热检查，在 ``glauber-results/`` 下保存两张数据表和两幅图。第三条直接用仓库里的数据重画，绘图需要安装 plot 扩展。

.. code-block:: console

   $ python examples/constrained_glauber.py
   $ python examples/constrained_glauber.py --study --workers 3 --reference docs/_data/glauber_fig3.csv
   $ python examples/constrained_glauber.py --redraw --out docs/_data --reference docs/_data/glauber_fig3.csv

* 有序初态下所有角度为零。16 个温度、每种方法各 8 个独立副本，:ref:`sp.replica_scan <api-replica_scan>` 从根种子 250505246 分配随机数流，每条轨迹的种子随表保存。
* 约束 Glauber 取 :math:`\Delta=0.1` ，尝试 :math:`200L^4` 次，在最后 :math:`50L^4` 次尝试中每轮记录一次。朗之万用 0.01 步长同步做 :math:`100L^2` 次欧拉更新，保留后半段。自利能量对照在整圆上均匀提议，做 :math:`50L^2` 轮，保留后半段。后者的半宽与轮数是教学实验选取的参数。
* ``m_sd`` 对等长副本的所有快照计算标准差，包含副本均值之间的波动。``m_sem`` 是 8 个副本均值的样本标准差除以 :math:`\sqrt{8}` 。``drift`` 为观测窗后半段减前半段的平均磁化。漂移小仍不能单独判定稳态，可参照 :doc:`XY 弛豫实验 <xy-study>` 延长预热并更换随机初态。
* 参考表由预印本第 5 版 PDF 第 5 页的矢量曲线读取。横坐标用 0.3 和 0.9 刻度校准，纵坐标分别用 0 至 0.9 和 0 至 15 校准，推得温度在 0.1 至 1.2 之间等距取 60 点。读图值有近似误差。论文使用 L = 100，每个温度 100 个副本，报告约束与朗之万的 :math:`T_c/J=0.79\pm0.04` ，自利规则为 :math:`0.86\pm0.02` 。标准误未包含尺寸效应、预热不足、有限提议宽度、时间离散和读图误差。这次小系统对照无法独立确定这些临界温度。

读图值与期刊正式版相差多少？
-----------------------------

我们将每种方法的 16 个温度与期刊第 1354 页两幅子图的曲线顶点逐一匹配。48 组数据中，磁化与比热的最大绝对差分别向上取整为 0.0000485 和 0.000586。这项核对只衡量转录误差，无法衡量小系统模拟与论文结果之间的偏差。

图 3 版权所有 © The Author(s) 2026（Shi、Moessner、Alert 和 Bukov），采用
`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__ 许可。这里选点、取舍小数位、用虚线重绘并叠加了 StatPhys 的模拟结果。论文作者的
`数据存档 <https://doi.org/10.5281/zenodo.19427734>`__ 单独提供。参考表只包含读图值。
