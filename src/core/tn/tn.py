"""Batched four-site MPS algebra for TN.

Cores are (trajectory, left bond, site, right bond) and the Fourier transforms
are unitary. A position-space sample includes sqrt(dv), so contraction gives
probabilities directly. The algebra makes no assumption about a gauge center.
"""
import torch
from torch.nn.functional import pad

REAL = torch.float64
COMPLEX = torch.complex128


def fft(cores, *, inverse=False):
    transform = torch.fft.ifft if inverse else torch.fft.fft
    return [transform(core, dim=2, norm='ortho') for core in cores[:3]] + [cores[3]]


def scale(cores, factors):
    return [cores[0] * factors[:, None, None, None], *cores[1:]]


def apply_internal(cores, matrix):
    core = torch.einsum('kj,bljr->blkr', matrix, cores[3])
    return [*cores[:3], core]


def _left(env, core):
    return torch.einsum('blm,blpi,bmpj->bij', env, core, core.conj())


def marginal(cores, axis):
    first = cores[0]
    left = first.new_ones((first.shape[0], 1, 1))
    right = left
    for core in cores[:axis]:
        left = _left(left, core)
    for core in reversed(cores[axis + 1:]):
        right = torch.einsum('bij,blpi,bmpj->blm', right, core, core.conj())
    site = cores[axis]
    return torch.einsum('blm,blpi,bmpj,bij->bp', left, site, site.conj(), right).real


def norm2(cores):
    return marginal(cores, 3).sum(dim=1).clamp_min(0)


def normalize(cores, norm):
    return scale(cores, torch.where(norm > 0, norm, 1.).rsqrt())


def _svd(matrix, chi_max, tolerance):
    """Truncate each row by its squared singular-value tail and pad its bonds.

    GPU 的 cusolver Zgesvdj 在某些小/病态批矩阵上会报
    CUSOLVER_STATUS_EXECUTION_FAILED（实测绿线初态的 c-core 就触发过）；
    小矩阵在 CPU 上反而快且稳，失败时退回 CPU。
    """
    try:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError:
        u, s, vh = torch.linalg.svd(matrix.cpu(), full_matrices=False)
        u, s, vh = u.to(matrix.device), s.to(matrix.device), vh.to(matrix.device)
    weights = s.square()
    tail = weights.flip([-1]).cumsum(-1).flip([-1])
    tail = torch.cat((tail[..., 1:], torch.zeros_like(tail[..., :1])), -1)
    total = weights.sum(-1, keepdim=True)
    keep = (tail > tolerance**2 * total).sum(-1) + 1
    keep = keep.clamp(max=min(int(chi_max), s.shape[-1]))
    width = int(keep.max())
    mask = torch.arange(width, device=matrix.device) < keep[..., None]
    # tail 长度 = s.shape[-1]，最后一项是 0（全保留 = 丢弃 0）。gather 索引
    # 必须 < 长度，而 keep 可达 s.shape[-1] ⇒ clamp 到 len-1。此前会触发
    # CUDA device-side assert（CPU 上是 IndexError）。
    loss = tail.gather(-1, keep.clamp(max=s.shape[-1] - 1)[..., None]).squeeze(-1)
    loss = loss / torch.where(total[..., 0] > 0, total[..., 0], 1.)
    return u[..., :width], s[..., :width] * mask, vh[..., :width, :], loss


class Compression:
    """One rank/tolerance rule for every MPS and a measured truncation diagnostic."""

    def __init__(self, chi_max, tolerance, device):
        self.chi_max = chi_max
        self.tolerance = tolerance
        self.max_discarded = torch.zeros((), dtype=REAL, device=device)

    def __call__(self, cores):
        # Right QR first makes the singular-value tails refer to the whole state.
        cores = list(cores)
        for site in range(3, 0, -1):
            b, left, dim, right = cores[site].shape
            matrix = cores[site].reshape(b, left, dim * right)
            q, r = torch.linalg.qr(matrix.mH)
            cores[site] = q.mH.reshape(b, q.shape[-1], dim, right)
            cores[site - 1] = torch.einsum('blpi,bij->blpj', cores[site - 1], r.mH)
        for site in range(3):
            b, left, dim, right = cores[site].shape
            u, s, vh, loss = _svd(cores[site].reshape(b, left * dim, right),
                                  self.chi_max, self.tolerance)
            rank = s.shape[-1]
            cores[site] = u.reshape(b, left, dim, rank)
            cores[site + 1] = torch.einsum('bij,bjpr->bipr', s[..., None] * vh,
                                            cores[site + 1])
            self.max_discarded = torch.maximum(self.max_discarded, loss.max())
        return cores


def add(a, b):
    """Exact sum via direct sums of the interior bonds."""
    cores = [torch.cat((a[0], b[0]), dim=-1)]
    for left, right in zip(a[1:3], b[1:3]):
        cores.append(torch.cat((pad(left, (0, right.shape[-1])),
                                pad(right, (left.shape[-1], 0))), dim=1))
    cores.append(torch.cat((a[3], b[3]), dim=1))
    return cores


def diagonal(cores, factors, compress):
    """Apply a diagonal operator in TT form. None denotes a one-site identity."""
    zipped = []
    needs_compression = False
    for core, factor in zip(cores, factors):
        if factor is None:
            zipped.append(core)
            continue
        op_left, dim, op_right = factor.shape
        if op_left == op_right == 1:
            zipped.append(core * factor[None])
            continue
        batch, left, _, right = core.shape
        value = torch.einsum('blpr,upv->bluprv', core, factor)
        zipped.append(value.reshape(batch, left * op_left, dim, right * op_right))
        needs_compression = True
    return compress(zipped) if needs_compression else zipped


def axis_column_factors(table, slots, axis, shape, tolerance):
    """TT of f(k_axis, c) from the SVD of the distinct recoil values."""
    if table.shape[-1] == 1:
        return tuple(table.reshape(1, -1, 1) if a == axis else None
                     for a in range(4)), table.real.new_zeros(())
    u, s, vh, discarded = _svd(table, min(table.shape), tolerance)
    rank = len(s)
    identity = torch.eye(rank, dtype=table.dtype, device=table.device)
    factors = [None] * axis + [(u * s).unsqueeze(0)]
    factors.extend(identity[:, None, :].expand(rank, d, rank) for d in shape[axis + 1:])
    factors.append(vh[:, slots, None])
    return tuple(factors), discarded


def profile_factors(array, tolerance, chi_max):
    """TT-SVD of a static three-dimensional diagonal profile."""
    dims = array.shape
    rest = array
    rank = 1
    factors = []
    discarded = array.real.new_zeros(())
    for dim in dims[:-1]:
        u, s, vh, loss = _svd(rest.reshape(rank * dim, -1), chi_max, tolerance)
        factors.append(u.reshape(rank, dim, len(s)))
        rank = len(s)
        rest = s[:, None] * vh
        discarded = torch.maximum(discarded, loss)
    factors.append(rest.reshape(rank, dims[-1], 1))
    return tuple(factors), discarded


def replace_rows(cores, rows, updated):
    """Replace selected trajectories, padding only the bonds that grew."""
    merged = []
    for old, new in zip(cores, updated):
        left = max(old.shape[1], new.shape[1])
        right = max(old.shape[-1], new.shape[-1])
        full = pad(old, (0, right - old.shape[-1], 0, 0, 0, left - old.shape[1]))
        new = pad(new, (0, right - new.shape[-1], 0, 0, 0, left - new.shape[1]))
        full.index_copy_(0, rows, new)
        merged.append(full)
    return merged
