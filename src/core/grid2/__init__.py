# -*- coding: utf-8 -*-
"""grid2：EL 单体三维外态的 torch 批处理引擎（独立验证中的新引擎）。

放在 ``src/`` 之外是有意的：``src/core/source_fingerprint.py`` 会遍历 ``src/`` 下
所有 ``*.py``，新文件一落进 ``src/`` 就会让正在跑的算例被判成"进程比源码旧"。
等本引擎通过"与现引擎逐位等价 + ≥5 倍速"验收后再整体移入 ``src/core/``。

模块
----
``kernel``    torch 张量内核（坐标/动量/吸收层/规范相位/局域指数/观测量）
``engine``    对外入口 ``evolve_grid2(...)``，签名与 ``src.core.evolve_grid`` 对齐
``selfcheck`` 自检（等价性 / npts 无关 / 轨迹数无关 / 自由飞行矩阵指数 / 速度）
"""
from .engine import evolve_grid2

__all__ = ['evolve_grid2']
