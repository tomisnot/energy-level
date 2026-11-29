# -*- coding: utf-8 -*-
"""tn：单体三维外态的张量网络（MPS）引擎。

与 ``grid2``（torch 稠密批处理）并列的第二种单体引擎：把外态写成
``psi(x,c) = sum_j g_j(x) v_j(c)`` 的低秩 MPS（键维 = Schmidt 秩），
``c`` 是内部态 × Sambe 光子块的列。均匀场下局域步退化为一个 K×K 矩阵，
反冲踢是可分离相位，因此单步代价 ~ O(K^3) 而非 O((n_xyz*K)^2)。

装配（``_assemble_grid_fields`` / ``_decay_channels`` / 吸收层 / 几何）与
``grid2`` 共用同一套 ``src.core`` 函数，保证两个引擎的哈密顿量与衰变通道
逐位一致；本包只替换传播器、初态、开系统与读出。

模块
----
``tn``/``lr``/``fast``     MPS 原语、局域步、踢、秩压缩、观测量
``acize``/``tte``          装配包装（复用 src.core 的场/几何/衰变）
``jumps_mps``/``open_sys`` 开系统（量子跳跃、BBR、反冲）
``tgpu``/``gopen``         GPU 批量版（同一套数学，torch 张量）
``engine``                 对外入口 ``evolve_tn(...)``，签名与 ``evolve_grid2`` 对齐
"""
from .engine import evolve_tn

__all__ = ["evolve_tn"]
