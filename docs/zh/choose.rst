选择求解器
============

先确定系统每一步如何变化。一个状态包含所有相互作用的坐标，一个副本代表该系统的一次独立实现。

连续状态
----------

.. list-table::
   :header-rows: 1

   * - 物理问题
     - 推荐接口
     - 验证方法
   * - 多个带惯性的粒子通过弹簧耦合
     - :ref:`sp.coupled_langevin <api-coupled_langevin>`
     - 解析最快的简正模，检查能量均分。
   * - 可以忽略动量
     - :ref:`sp.overdamped <api-overdamped>`
     - 检查短时扩散系数。
   * - 热浴带有指数衰减的记忆
     - :ref:`sp.generalized <api-generalized>`
     - 同时解析惯性和热浴时间尺度。
   * - 多个坐标共享维纳噪声
     - :ref:`sp.solve_vector <api-solve_vector>`
     - 检查增量协方差和守恒律。
   * - 粒子具有自驱动速度
     - :ref:`sp.active_particles <api-active_particles>`
     - 比较长短时间的均方位移。

离散事件与采样
----------------

整数状态的竞争跳跃可用 :ref:`sp.jump_process <api-jump_process>` 按总速率抽取事件时间。事件频率高时可用 :ref:`sp.tau_leap <api-tau_leap>` 合并跳跃。把步长减半，与小系统的精确结果比较分布并检查守恒量。

从稳态分布中采样可用 :ref:`sp.metropolis_hastings <api-metropolis_hastings>` 。蒙特卡洛步数通常不对应物理时间。临界附近的 Ising 系统可用 :ref:`sp.sample_ising <api-sample_ising>` 进行 Wolff 单簇更新，详见 :doc:`临界关联函数对照 <../applications/wolff>` 。

验证和扩展
------------

#. 用小系统与可解极限或实验观测量做对照。
#. 将步长减半，保持总物理时间和预热时间相同。
#. 改变初态，用独立副本估计误差。
#. 根据 :doc:`scaling` 选择稀疏表示、在线统计与存储方案。

对于非互易作用，先检查平衡假设是否成立，再决定能否使用细致平衡或玻尔兹曼分布。
