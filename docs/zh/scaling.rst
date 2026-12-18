多自由度模拟
====================================

一个模型的自由度由状态坐标数决定。副本的数量由 paths 或独立种子决定。两个概念必须分别指定。

.. code-block:: python

   import numpy as np
   from scipy import sparse
   import statphys as sp

稀疏有向耦合网络
------------------------------------------------

弹簧矩阵的第 i 行决定第 i 个节点受到的作用，转置会改变作用方向。每个分量沿相同的边单独耦合。本例演化三万个坐标，只记录十次标量测量。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: network

.. code-block:: python

   print(network())

非线性场和记忆效应
------------------------------------------------

回调函数收到完整数组。指数记忆核为每个坐标增加一个辅助力。每五十步记录一次，含初始时刻共三帧。先解析最快的弛豫尺度，再减少保存频率。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: field

.. code-block:: python

   print(field())

乘性噪声
------------------------------------------------

对角扩散振幅仅需每个坐标一个数，漂移项负责耦合。输出轴依次是时间、副本、格点。Euler 对应伊藤解释，Heun 对应斯特拉托诺维奇解释。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: diagonal_sde

此例使用 Milstein 方法，每个振幅仅依赖自身坐标，需提供相应导数并使用独立噪声。若振幅依赖其他格点，不能直接使用这个局域修正项。

.. code-block:: python

   print(diagonal_sde())

相邻格点共享噪声
------------------------------------------------

常量稀疏矩阵把独立噪声映射到各格点，每列之和为零。确定性和随机增量都守恒。稠密 driver_cov 需要平方级存储和矩阵分解。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: correlated_sde

.. code-block:: python

   print(correlated_sde())

蒙特卡洛在线统计
------------------------------------------------

采样器计算整个构型的联合对数密度。关闭轨迹存储后仍保留末态、接受率和在线统计。示例只演示数据流，全局随机游走在高维下可能混合很慢。应结合小规模轨迹和不同初态检查。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: monte_carlo

.. code-block:: python

   print(monte_carlo())

稀疏整数跳跃
------------------------------------------------

整数变化矩阵中每行表示一个通道。该例总量守恒为一百万。时间步内速率被冻结，若越过边界应减小步长。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: jumps

.. code-block:: python

   print(jumps())

精确事件与在线统计
----------------------------

直接 Gillespie 方法每次事件扫描所有速率。稀疏变化矩阵配合关闭存储，可以只保留末态和按停留时间加权的均值。该例末态总量和时间平均总量都应为一万。内存不会随事件数增加，计算时间仍受通道数和事件数限制。

.. literalinclude:: ../../examples/high_dimension.py
   :pyobject: exact_jumps

.. code-block:: python

   print(exact_jumps())

内存与算法选择
----------------------

一百万个双精度坐标仅占约 7.63 MiB。若建立一百万阶方阵，单个矩阵即约 7.28 TiB。
优先使用近邻模板、稀疏图和对角或稀疏噪声。保存构型时，内存还和记录的帧数成正比。
通用稠密线性精确转移、任意记忆核以及有限状态速率矩阵仍有独立的规模限制。

:doc:`示例代码与文献出处 <sources>`
