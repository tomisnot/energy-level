# -*- coding: utf-8 -*-
"""统一的进度协议：**一份权重、一份映射**，算法→执行→Web 共用。

三槽约定（沿用既有写法，不推翻）：

```text
arr = [阶段内进度 0..1, 取消标志, 阶段号 0/1/2, 阶段名（可选）]
```

* 阶段号决定权重：``PHASES`` 是**唯一**一份阶段表，Web/GUI 不再各写一套
  12%/86%/2% 的魔数。
* 第 4 槽是可选的**阶段名**（如"对角化""测量 Pauli"），让"这一步没有细粒度
  进度"也能说清在干什么 —— 比把进度条冻在某个数字上诚实。
* 只有两槽的旧数组仍然可用：按"全程一个阶段"解释。

精度约定（这是**能力**，不是保证）：算法应尽量在"成本可分的边界"写进度；
写不出内部进度时必须至少更新阶段名，不许把一整段长时间工作伪装成 0 个事件。
"""
from __future__ import annotations

#: 阶段 → (名字, 占总时长权重)。权重是**经验分配**，不是测量值；
#: 改这里会同时改变 Web 与 GUI，不允许调用方再各自硬编码。
PHASES = (('准备', 0.10), ('计算', 0.82), ('收尾', 0.08))

#: 未声明阶段名时用的兜底标签（与 PHASES 顺序一致）。
PHASE_LABELS = tuple(name for name, _ in PHASES)


def phase_of(arr, default: int = 1) -> int:
    """读阶段号；非法/缺失用 ``default``（"准备"还是"计算"由调用方决定）。

    旧行为是"建成 RunSpec 前算准备、之后算计算"，这个判断只有监视层知道
    （它手上有 ``input_version``），所以默认值必须能传进来。
    """
    if arr is None or len(arr) <= 2:
        return default if 0 <= default < len(PHASES) else 1
    try:
        phase = int(float(arr[2]))
    except (TypeError, ValueError):
        return default if 0 <= default < len(PHASES) else 1
    return phase if 0 <= phase < len(PHASES) else (default if 0 <= default < len(PHASES) else 1)


def label_of(arr, default: int = 1) -> str:
    """阶段名：优先第 4 槽，否则用阶段表。"""
    if arr is not None and len(arr) > 3 and str(arr[3] or '').strip():
        return str(arr[3]).strip()
    return PHASE_LABELS[phase_of(arr, default)]


def overall(arr, default: int = 1) -> float:
    """三槽/四槽 → 0..1 的总进度（Web 进度条唯一入口）。"""
    if arr is None:
        return 0.0
    try:
        frac = float(arr[0])
    except (TypeError, ValueError):
        frac = 0.0
    if frac != frac:                          # NaN
        frac = 0.0
    frac = 0.0 if frac < 0 else 1.0 if frac > 1 else frac
    if len(arr) <= 2:                         # 旧式两槽：就是全局比例
        return frac
    phase = phase_of(arr, default)
    start = sum(weight for _, weight in PHASES[:phase])
    return min(1.0, start + PHASES[phase][1] * frac)


def set_progress(arr, phase: int, frac: float, label: str | None = None) -> None:
    """写阶段内进度（可选阶段名）。``arr`` 为 None 时静默跳过。"""
    if arr is None:
        return
    try:
        value = float(frac)
    except (TypeError, ValueError):
        value = 0.0
    if value != value:
        value = 0.0
    # ⚠ 先写阶段、再写分数：监视线程是**无锁读**的，反过来写会出现
    # "旧阶段的 100%"（例如计算阶段的 1.0 = 92%，而不是收尾的 100%）。
    if len(arr) > 2:
        arr[2] = float(int(phase))
    if len(arr) > 3:
        # label=None 表示"回到阶段表默认名"，必须清掉上一阶段留下的名字，
        # 否则切阶段后标签会一直停在旧值上。
        arr[3] = '' if label is None else str(label)
    arr[0] = 0.0 if value < 0 else 1.0 if value > 1 else value


__all__ = ['PHASES', 'PHASE_LABELS', 'phase_of', 'label_of', 'overall',
           'set_progress']
