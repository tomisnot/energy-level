# -*- coding: utf-8 -*-
"""显存计量与**有界**释放：两个 GPU 后端（swap-tebd-gpu / tdvp-cuda）共用。

为什么需要这一份单独的东西：

* **计量**：进程级 ``max_memory_allocated`` 只增不减，会把"上一次运行的峰值"
  当成"这一次还在涨"。每次运行从自己的峰值重新计，才能判断是不是真泄漏。
* **释放**：χ 随纠缠增长 ⇒ 每步 θ/SVD 的临时量尺寸跟着变 ⇒ 分配器缓存的旧
  尺寸块再也用不上（碎片）。长任务里表现为"显存一直涨"，其实是空闲块没还。

判决口径（避免把正常峰值当泄漏）：

* ``allocated`` 是**活张量**占的；它不回落才是泄漏。
* ``reserved - allocated`` 是**缓存空闲块**；只有它够大时才值得清一次，
  否则 ``empty_cache`` 只是把马上要复用的块还给驱动，白付一次同步。
"""
from __future__ import annotations

#: 空闲缓存超过这个量（且超过 reserved 的这个比例）才真正释放。
DEFAULT_RELEASE_SLACK_MB = 256.0
DEFAULT_RELEASE_RESERVED_FRACTION = 0.25


def gpu_memory(torch, device=None):
    """当前设备的显存计量（MB）；没有 CUDA 时返回 ``None``（不编造）。"""
    try:
        if not torch.cuda.is_available():
            return None
        return dict(
            allocated_mb=torch.cuda.memory_allocated(device) / 2 ** 20,
            reserved_mb=torch.cuda.memory_reserved(device) / 2 ** 20,
            peak_allocated_mb=torch.cuda.max_memory_allocated(device) / 2 ** 20,
            peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 2 ** 20)
    except Exception:                                     # noqa: BLE001
        return None


def reset_peak(torch, device=None):
    """把峰值统计归零（每次运行开始时调；不归零就分不清跨运行累积）。"""
    try:
        torch.cuda.reset_peak_memory_stats(device)
        return True
    except Exception:                                     # noqa: BLE001
        return False


def release_if_fragmented(torch, device=None, slack_mb=DEFAULT_RELEASE_SLACK_MB,
                          fraction=DEFAULT_RELEASE_RESERVED_FRACTION):
    """缓存里的空闲显存够多时归还驱动；返回是否真的清了一次。

    调用点应当选在"没有半成品张量"的地方（帧/步的边界），不要塞进内层 sweep。
    """
    try:
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
    except Exception:                                     # noqa: BLE001
        return False
    idle = reserved - allocated
    if idle <= max(float(slack_mb) * 2 ** 20,
                   float(fraction) * max(reserved, 1)):
        return False
    torch.cuda.empty_cache()
    return True


def release_all(torch, device=None):
    """运行结束时的无条件释放：结果只留 host 数据，GPU 上已无引用。"""
    try:
        torch.cuda.empty_cache()
        return True
    except Exception:                                     # noqa: BLE001
        return False

def release_all_if_cuda():
    """**不需要调用方传 ``torch``** 的兜底释放：取消/异常路径专用。

    为什么要有它：后端里的 ``release_all`` 都写在"正常返回前"，一旦用户取消
    （``check_cancel`` 抛 ``RuntimeError``）或中途异常，那几行根本执行不到，
    分配器缓存的成百 MB 就留在显存里（实测 χ=256 的取消会留下数百 MB）。
    引擎层在 ``finally`` 里调本函数，正常/取消/异常三条路径就都收敛。

    没有 CUDA（或没装 torch）时是**静默 no-op**：这条路径不该再抛错。
    """
    try:
        import torch
    except Exception:                                     # noqa: BLE001
        return False
    try:
        if not torch.cuda.is_available():
            return False
    except Exception:                                     # noqa: BLE001
        return False
    return release_all(torch)


__all__ = ['gpu_memory', 'reset_peak', 'release_if_fragmented', 'release_all',
           'release_all_if_cuda', 'DEFAULT_RELEASE_SLACK_MB',
           'DEFAULT_RELEASE_RESERVED_FRACTION']