"""Conservative numerical workspace bounds, expressed in MiB."""
import math
from contextlib import contextmanager


def budget_bytes(memory_budget_mb):
    if memory_budget_mb is None:
        return None
    value = float(memory_budget_mb)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('memory_budget_mb 必须是有限正数')
    return int(value * 1024**2)


def dense_limit(dense_max, memory_budget_mb, copies=4):
    budget = budget_bytes(memory_budget_mb)
    return int(dense_max) if budget is None else min(int(dense_max), int(math.sqrt(budget/(16*copies))))


def require_workspace(size, memory_budget_mb, description):
    budget = budget_bytes(memory_budget_mb)
    if budget is not None and size > budget:
        raise ValueError('%s 预计至少 %.2f MiB，超过预算 %.2f MiB' %
                         (description, size/1024**2, budget/1024**2))


def resolve_cuda_device(torch, device):
    """Resolve CUDA's current device before calling allocator APIs."""
    target = torch.device(device)
    if target.type != 'cuda' or not torch.cuda.is_available():
        return None
    return target if target.index is not None else torch.device('cuda', torch.cuda.current_device())


@contextmanager
def cuda_memory_budget(device, fraction):
    """Set a per-process cap on the selected GPU and report its actual size."""
    if isinstance(fraction, bool) or not 0 < float(fraction) <= 1:
        raise ValueError('manybody.memory_budget_fraction 必须满足 0 < 比例 ≤ 1')
    import torch

    target = resolve_cuda_device(torch, device)
    if target is None:
        raise ValueError('manybody.memory_budget_fraction 需要执行设备上的可用 CUDA GPU')
    fraction = float(fraction)
    total_mb = torch.cuda.get_device_properties(target).total_memory / 1024**2
    get_fraction = getattr(torch.cuda, 'get_per_process_memory_fraction', None)
    previous = get_fraction(target) if get_fraction else 1.0
    torch.cuda.set_per_process_memory_fraction(fraction, target)
    try:
        yield dict(memory_budget_fraction=fraction, memory_fraction=fraction,
                   memory_budget_mb=fraction * total_mb, device_total_mb=total_mb)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, target)
