"""CUDA local eigensolver for TeNPy's U(1) two-site DMRG."""
from dataclasses import dataclass

import numpy as np
import torch

from .idmrg_local import TwoSiteBlocks, _CpuTwoSiteAction, workspace_size
from .resources import resolve_cuda_device


def require_cuda_device(method='cuda_lanczos'):
    device = resolve_cuda_device(torch, 'cuda')
    if device is None:
        raise RuntimeError(f'{method} 需要运行设备具备可用的 CUDA GPU 和 CUDA 版 PyTorch')
    return device


class CudaTwoSiteAction:
    """Keep a local contraction plan and its workspace on the selected GPU."""

    def __init__(self, effective, guess, device, *, layout=None, dtype=torch.complex128):
        self.device = device
        self.dtype = dtype
        self.layout = TwoSiteBlocks(effective, guess) if layout is None else layout
        self.blocks, self.size = self.layout.blocks, self.layout.size
        self.products = tuple(self.layout.products(self.upload))
        self.workspace = torch.empty(workspace_size(self.products), dtype=dtype, device=device)

    def upload(self, array):
        return torch.as_tensor(array, dtype=self.dtype, device=self.device)

    def pack(self, theta):
        return self.upload(self.layout.pack(theta))

    def unpack(self, vector, template):
        return self.layout.unpack(vector.cpu().numpy(), template)

    def matvec(self, vector):
        incoming_vector = vector.to(self.dtype)
        out = torch.zeros_like(incoming_vector)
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
    if n_min < 2 or n_max < 1:
        raise ValueError('CUDA Lanczos 要求 N_min >= 2 且 N_max >= 1')

    norm = torch.linalg.vector_norm(initial).item()
    if norm < cutoff:
        raise ValueError(f'CUDA Lanczos 初始向量范数过小（{norm:g}）')
    basis = [initial / norm]
    projection = np.zeros((n_max, n_max))
    previous_energy = np.inf
    for k in range(n_max):
        vector = basis[k]
        work = action(vector)
        alpha = torch.vdot(vector, work).real
        work = work - alpha * vector
        if reortho:
            for previous in basis[:-1]:
                work -= torch.vdot(previous, work) * previous
        elif k:
            work -= beta * basis[k - 1]
        beta = torch.linalg.vector_norm(work)
        diagonal, tail = torch.stack((alpha, beta)).cpu().numpy()
        projection[k, k] = diagonal
        values, vectors = np.linalg.eigh(projection[:k + 1, :k + 1])
        energy, coeff = values[0], vectors[:, 0]
        gap = float(values[1] - energy) if k else 0.
        residual = abs(coeff[-1]) * tail
        residual_target = np.sqrt(p_tol) * max(gap, min_gap)
        exhausted = k + 1 == n_max
        if tail < cutoff or exhausted:
            break
        if k + 1 >= n_min and residual < residual_target and previous_energy - energy < e_tol:
            break
        previous_energy = energy
        projection[k + 1, k] = projection[k, k + 1] = tail
        basis.append(work / beta)

    weights = torch.as_tensor(coeff, dtype=initial.dtype, device=initial.device)
    result = weights @ torch.stack(basis)
    return _RitzPair(float(energy), result / torch.linalg.vector_norm(result), k + 1,
                     gap, float(residual), float(residual_target), exhausted)


def cuda_local_ground_state(effective, guess, options, device):
    try:
        with torch.no_grad():
            action = CudaTwoSiteAction(effective, guess, device)
            initial = action.pack(guess)
            ritz = _lanczos(action.matvec, initial, options)
            overlap = torch.vdot(initial, ritz.vector).abs().item()
            theta = action.unpack(ritz.vector, guess)
    except torch.OutOfMemoryError as exc:
        raise RuntimeError('iDMRG 局部求解显存不足，请降低 chi_max 或使用 diag_method="default"') from exc
    return ritz.energy, theta, ritz.iterations, 1.0 - overlap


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
            action = CudaTwoSiteAction(effective, guess, device, layout=layout, dtype=torch.complex64)
            vector = torch.as_tensor(initial, dtype=torch.complex128, device=device)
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
