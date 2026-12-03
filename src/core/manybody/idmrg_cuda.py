"""PyTorch CUDA contractions and Lanczos for TeNPy's two-site DMRG."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .idmrg_local import TwoSiteBlocks, _CpuTwoSiteAction, workspace_size
from .resources import resolve_cuda_device


def require_cuda_device(method='cuda_lanczos', device='cuda'):
    device = resolve_cuda_device(torch, device)
    if device is None:
        raise RuntimeError(f'{method} 需要运行设备具备可用的 CUDA GPU 和 CUDA 版 PyTorch')
    return device


def _product_dimensions(product):
    _, shape, _, out_shape, first, _, reverse = product
    in_rows, in_cols = shape[::-1] if reverse else shape
    out_rows, out_cols = out_shape[::-1] if reverse else out_shape
    return first.shape[0] // out_rows, (out_rows, in_rows, in_cols, out_cols)


def _contraction_cost(dims):
    out_rows, in_rows, in_cols, out_cols = dims
    return out_rows * in_cols * (in_rows + out_cols)


def _groups(products):
    """Batch nearby shapes with the same MPO width and a bounded padding cost."""
    by_width = defaultdict(list)
    for product in products:
        width, dims = _product_dimensions(product)
        by_width[width].append((dims, product))
    for width, items in by_width.items():
        groups = []
        for dims, product in sorted(items, key=lambda row: _contraction_cost(row[0]), reverse=True):
            cost = _contraction_cost(dims)
            for index, (shape, unpadded, members) in enumerate(groups):
                padded = tuple(map(max, zip(shape, dims)))
                if (len(members) + 1) * _contraction_cost(padded) <= 2 * (unpadded + cost):
                    members.append(product)
                    groups[index] = padded, unpadded + cost, members
                    break
            else:
                groups.append((dims, cost, [product]))
        for dims, _, members in groups:
            yield width, dims, members


def _packed_upload(arrays, dtype, device):
    """Transfer one contiguous buffer, then view each operand on the device."""
    host = np.empty(sum(array.size for array in arrays), dtype=dtype)
    start = 0
    for array in arrays:
        end = start + array.size
        host[start:end] = array.reshape(-1)
        start = end
    data = torch.from_numpy(host).to(device, non_blocking=True)
    start = 0
    for array in arrays:
        end = start + array.size
        yield data[start:end].view(array.shape)
        start = end


def _batch_arrays(width, dims, members, dtype, size):
    """Pad factors with zeros and keep only valid entries of each result."""
    out_rows, in_rows, in_cols, out_cols = dims
    count = len(members)
    first = np.zeros((count, out_rows, width, in_rows), dtype=dtype)
    second = np.zeros((count, width, in_cols, out_cols), dtype=dtype)
    source_map = np.full((count, in_rows, in_cols), size, np.int64)
    targets, valid = [], []
    for i, product in enumerate(members):
        source, shape, target, out_shape, lhs, rhs, reverse = product
        _, (rows_out, rows_in, cols_in, cols_out) = _product_dimensions(product)
        first[i, :rows_out, :, :rows_in] = lhs.reshape(rows_out, width, rows_in)
        second[i, :, :cols_in, :cols_out] = rhs.reshape(width, cols_in, cols_out)
        read = np.arange(source.start, source.stop).reshape(shape)
        write = np.arange(target.start, target.stop).reshape(out_shape)
        source_map[i, :rows_in, :cols_in] = read.T if reverse else read
        targets.append((write.T if reverse else write).ravel())
        valid.append((i * out_rows * out_cols
                      + np.arange(rows_out)[:, None] * out_cols + np.arange(cols_out)).ravel())
    return ((first.reshape(count, out_rows * width, in_rows),
             second.reshape(count, width * in_cols, out_cols)),
            (source_map, np.concatenate(targets), np.concatenate(valid)))


def _precision(dtype, mixed):
    if dtype.kind == 'c':
        return np.complex64 if mixed else np.complex128
    return np.float32 if mixed else np.float64


class CudaTwoSiteAction:
    """Group charge blocks into two batched GEMMs per group."""

    def __init__(self, layout, products, device, *, mixed=False):
        dtype = _precision(layout.dtype, mixed)
        self.dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
        groups = list(_groups(products))
        factors, indices = [], []
        for width, dims, members in groups:
            if len(members) == 1:
                factors.extend(members[0][4:6])
            else:
                operands, maps = _batch_arrays(width, dims, members, dtype, layout.size)
                factors.extend(operands)
                indices.extend(maps)
        factors = _packed_upload(factors, dtype, device)
        indices = _packed_upload(indices, np.int64, device)
        self.products, self.batches = [], []
        for _, dims, members in groups:
            first, second = next(factors), next(factors)
            if len(members) == 1:
                product, = members
                self.products.append((*product[:4], first, second, product[-1]))
            else:
                source, target, valid = next(indices), next(indices), next(indices)
                self.batches.append((dims[0], first, second, source, target, valid))
        self.workspace = torch.empty(workspace_size(self.products), dtype=self.dtype, device=device)

    def matvec(self, vector):
        incoming_vector = vector.to(self.dtype)
        out = torch.zeros_like(incoming_vector)
        if self.batches:
            padded = torch.nn.functional.pad(incoming_vector, (0, 1))
            for rows, first, second, source, target, valid in self.batches:
                incoming = padded[source]
                intermediate = torch.bmm(first, incoming)
                values = torch.bmm(intermediate.view(len(source), rows, -1), second)
                out.index_add_(0, target, values.flatten().index_select(0, valid))
        for source, shape, target, out_shape, first, second, reverse in self.products:
            incoming = incoming_vector[source].view(shape)
            outgoing = out[target].view(out_shape)
            if reverse:
                incoming, outgoing = incoming.T, outgoing.T
            rows, cols = first.shape[0], incoming.shape[1]
            intermediate = self.workspace[:rows * cols].view(rows, cols)
            torch.mm(first, incoming, out=intermediate)
            outgoing.addmm_(intermediate.view(outgoing.shape[0], -1), second)
        return out.to(vector.dtype)


@dataclass(frozen=True)
class _RitzPair:
    energy: float
    vector: torch.Tensor
    iterations: int
    gap: float
    residual: float
    residual_target: float
    exhausted: bool


def _lanczos(action, initial, options):
    """Use TeNPy's local stopping criteria with the large vectors on CUDA."""
    n_min = options.get('N_min', 2)
    n_max = options.get('N_max', 20)
    p_tol = options.get('P_tol', 1.e-14)
    e_tol = options.get('E_tol', np.inf)
    min_gap = options.get('min_gap', 1.e-12)
    cutoff = options.get('cutoff', 100 * np.finfo(np.float64).eps)
    reortho = options.get('reortho', False)
    if n_min < 2 or n_max < 1 or cutoff <= 0:
        raise ValueError('CUDA Lanczos 要求 N_min >= 2、N_max >= 1、cutoff > 0')

    norm = torch.linalg.vector_norm(initial).item()
    if norm < cutoff:
        raise ValueError(f'CUDA Lanczos 初始向量范数过小（{norm:g}）')
    basis = [initial / norm]
    projection = np.zeros((n_max, n_max))
    previous_energy = np.inf
    start = 0
    beta = None
    while start < n_max:
        # Warm states often converge in two steps. Check early once, then
        # transfer several coefficients together and retain the earliest hit.
        count = n_min if start == 0 else 2 if start < 4 else 4
        stop = min(n_max, start + count)
        scalars = []
        for k in range(start, stop):
            vector = basis[k]
            work = action(vector)
            alpha = torch.vdot(vector, work).real
            work = work - alpha * vector
            if reortho:
                for j in range(k):
                    work -= torch.vdot(basis[j], work) * basis[j]
            elif k:
                work -= beta * basis[k - 1]
            beta = torch.linalg.vector_norm(work)
            scalars.extend((alpha, beta))
            if k + 1 < n_max:
                basis.append(work / beta.clamp_min(cutoff))
        coefficients = torch.stack(scalars).cpu().numpy().reshape(-1, 2)
        for k, (diagonal, tail) in enumerate(coefficients, start):
            projection[k, k] = diagonal
            values, vectors = np.linalg.eigh(projection[:k + 1, :k + 1])
            energy, coeff = values[0], vectors[:, 0]
            gap = float(values[1] - energy) if k else 0.
            residual = abs(coeff[-1]) * tail
            residual_target = np.sqrt(p_tol) * max(gap, min_gap)
            exhausted = k + 1 == n_max
            converged = k + 1 >= n_min and residual < residual_target and previous_energy - energy < e_tol
            if tail < cutoff or exhausted or converged:
                weights = torch.as_tensor(coeff, dtype=initial.dtype, device=initial.device)
                result = weights @ torch.stack(basis[:k+1])
                return _RitzPair(float(energy), result / torch.linalg.vector_norm(result), k + 1,
                                 gap, float(residual), float(residual_target), exhausted)
            previous_energy = energy
            projection[k + 1, k] = projection[k, k + 1] = tail
        start = stop


def cuda_local_ground_state(effective, guess, options, device):
    layout = TwoSiteBlocks(effective, guess)
    products = tuple(layout.products(np.ascontiguousarray))
    start = layout.pack(guess).astype(_precision(layout.dtype, mixed=False), copy=False)
    try:
        with torch.no_grad():
            action = CudaTwoSiteAction(layout, products, device)
            initial = torch.as_tensor(start, device=device)
            ritz = _lanczos(action.matvec, initial, options)
            candidate = ritz.vector.cpu().numpy()
    except torch.OutOfMemoryError as exc:
        raise RuntimeError('DMRG 局部求解显存不足，请降低 chi_max 或使用 CPU 局部求解') from exc
    return ritz.energy, layout.unpack(candidate, guess), ritz.iterations, 1. - abs(np.vdot(start, candidate))


def _accept_mixed_ritz(ritz, energy, residual):
    if not np.isfinite([energy, residual, ritz.energy, ritz.gap, ritz.residual]).all():
        return False
    if ritz.gap <= 4 * max(residual, abs(energy - ritz.energy)):
        return False
    if ritz.exhausted:
        # TeNPy returns its last Ritz pair at the iteration cap. Limit the
        # additional residual from single-precision contractions in that case.
        return residual <= max(ritz.residual_target, 1.1 * ritz.residual)
    return residual < ritz.residual_target


def mixed_local_ground_state(effective, guess, options, device):
    """Search with FP32 products and accept using an independent FP64 action."""
    layout = TwoSiteBlocks(effective, guess)
    initial = layout.pack(guess)
    cpu = _CpuTwoSiteAction(layout)
    try:
        with torch.no_grad():
            action = CudaTwoSiteAction(layout, cpu.products, device, mixed=True)
            vector = torch.as_tensor(initial, device=device)
            ritz = _lanczos(action.matvec, vector, options)
            candidate = ritz.vector.cpu().numpy()
    except (torch.OutOfMemoryError, np.linalg.LinAlgError):
        return cpu.ground_state(guess, options), False

    applied = cpu.apply(candidate)
    energy = float(np.vdot(candidate, applied).real)
    residual = float(np.linalg.norm(applied - energy * candidate))
    if not _accept_mixed_ritz(ritz, energy, residual):
        return cpu.ground_state(guess, options), False
    theta = layout.unpack(candidate, guess)
    overlap = abs(np.vdot(initial, candidate))
    return (energy, theta, ritz.iterations, 1. - overlap), True
