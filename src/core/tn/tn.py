"""Batched four-site MPS algebra for TN.

Cores are (trajectory, left bond, site, right bond) and the Fourier transforms
are unitary. A position-space sample includes sqrt(dv), so contraction gives
probabilities directly. The algebra makes no assumption about a gauge center.
A missing spatial core means that coordinate and the internal site share
the last tensor. The other spatial tensors are rank-one factors.
"""
import torch
from torch.nn.functional import pad

REAL = torch.float64
COMPLEX = torch.complex128


def paired_axis(cores):
    for axis in range(3):
        if cores[axis] is None:
            return axis
    return None


def fft(cores, *, inverse=False, axes=range(3)):
    transform = torch.fft.ifft if inverse else torch.fft.fft
    result = list(cores)
    for axis in axes:
        site, dim = (3, 1) if cores[axis] is None else (axis, 2)
        result[site] = transform(cores[site], dim=dim, norm='ortho')
    return result


def pair(cores, axis):
    """Contract a rank-one initial layout according to its coupled coordinate."""
    if axis is None:
        return cores
    result = list(cores)
    result[3] = (cores[axis][:, 0] @ cores[3][..., 0])[..., None]
    result[axis] = None
    return result


def multiply_spatial(cores, factors):
    """Multiply each axis by a (trajectory, coordinate) diagonal."""
    result = list(cores)
    for axis, factor in enumerate(factors):
        if factor is None:
            continue
        if cores[axis] is None:
            result[3] = result[3] * factor[:, :, None, None]
        else:
            result[axis] = cores[axis] * factor[:, None, :, None]
    return result


def scale(cores, factors):
    site = 1 if cores[0] is None else 0
    result = list(cores)
    result[site] = cores[site] * factors[:, None, None, None]
    return result


def scale_columns(core, factors, columns):
    if columns is None:
        return core * factors
    values = core.index_select(2, columns) * factors.index_select(2, columns)
    return core.new_zeros(core.shape).index_copy_(2, columns, values)


def take_rows(cores, rows):
    return [None if core is None else core.index_select(0, rows) for core in cores]


def apply_internal(cores, matrix):
    if matrix.layout == torch.sparse_coo:
        columns = cores[3].movedim(2, 0)
        value = torch.sparse.mm(matrix, columns.flatten(1))
        core = value.reshape(matrix.shape[0], *columns.shape[1:]).movedim(0, 2)
    else:
        core = torch.einsum('kj,bljr->blkr', matrix, cores[3])
    return [*cores[:3], core]


def _left(env, core):
    return torch.einsum('blm,blpi,bmpj->bij', env, core, core.conj())


def _paired_amplitudes(cores):
    return tuple(cores[3][..., 0] if core is None else core[:, 0, :, 0] for core in cores[:3])


def paired_weights(cores):
    """Return the three factors' densities in physical coordinate order."""
    return tuple(value.real.square() + value.imag.square() for value in _paired_amplitudes(cores))


def marginal(cores, axis, columns=None):
    coupled = paired_axis(cores)
    if coupled is not None:
        a, b = (i for i in range(3) if i != coupled)
        if axis == 3:
            right = cores[3][..., 0]
            if columns is not None:
                right = right.index_select(2, columns)
            x = torch.linalg.vector_norm(cores[a][:, 0, :, 0], dim=1).square()
            y = torch.linalg.vector_norm(cores[b][:, 0, :, 0], dim=1).square()
            result = torch.linalg.vector_norm(right, dim=1).square() * (x * y)[:, None]
            if columns is not None:
                result = result.new_zeros((len(result), cores[3].size(2))).index_copy_(1, columns, result)
            return result
        weights = list(paired_weights(cores))
        weights[coupled] = weights[coupled].sum(2)
        a, b = (i for i in range(3) if i != axis)
        return weights[axis] * (weights[a].sum(1) * weights[b].sum(1))[:, None]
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


def internal_density(cores):
    """Trace over the three spatial cores."""
    right = cores[3][..., 0]
    if paired_axis(cores) is not None:
        a, b = (core.abs().square().sum((1, 2, 3)) for core in cores[:3] if core is not None)
        return (right.transpose(1, 2) @ right.conj()) * (a * b)[:, None, None]
    left = cores[0].new_ones((cores[0].shape[0], 1, 1))
    for core in cores[:3]:
        left = _left(left, core)
    return right.transpose(1, 2) @ left @ right.conj()


def _contract_pair(weights, train, axis):
    """Contract both sides of the coordinate paired with the internal site."""
    left = train[0].new_ones((len(weights[0]), 1))
    right = train[3][None, ..., 0]
    for site in range(axis):
        left = torch.einsum('bi,ipj,bp->bj', left, train[site], weights[site])
    for site in range(2, axis, -1):
        right = torch.einsum('ipj,bjs,bp->bis', train[site], right, weights[site])
    return torch.einsum('bi,ipj,bjs,bps->b', left, train[axis], right, weights[axis])


def diagonal_expectation(cores, operator):
    """Contract the diagonal MPO with the bra and ket without applying it."""
    axis = paired_axis(cores)
    if axis is not None:
        weights = tuple(w.to(operator[0].dtype) for w in paired_weights(cores))
        return _contract_pair(weights, operator, axis).real
    env = cores[0].new_ones((cores[0].shape[0], 1, 1, 1))
    for core, factor in zip(cores, operator):
        env = torch.einsum('biju,bipr,bjps,upv->brsv', env, core, core.conj(), factor)
    return env[:, 0, 0, 0].real


def overlap(cores, mode):
    """Overlap with a fixed MPS. Its outer product is a factorized MPO."""
    axis = paired_axis(cores)
    if axis is not None:
        return _contract_pair(_paired_amplitudes(cores), tuple(core.conj() for core in mode), axis)
    env = cores[0].new_ones((cores[0].shape[0], 1, 1))
    for core, bra in zip(cores, mode):
        env = torch.einsum('bli,blpr,ips->brs', env, core, bra.conj())
    return env[:, 0, 0]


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
    if chi_max is not None:
        keep = keep.clamp(max=chi_max)
    width = int(keep.max())
    mask = torch.arange(width, device=matrix.device) < keep[..., None]
    # tail[k] sums the weights after index k. The last kept index is keep - 1.
    loss = tail.gather(-1, (keep - 1)[..., None]).squeeze(-1)
    loss = loss / torch.where(total[..., 0] > 0, total[..., 0], 1.)
    return u[..., :width], s[..., :width] * mask, vh[..., :width, :], loss


class Compression:
    """One rank/tolerance rule for every MPS and a measured truncation diagnostic."""

    def __init__(self, chi_max, tolerance, device):
        self.chi_max = chi_max
        self.tolerance = tolerance
        self.max_discarded = torch.zeros((), dtype=REAL, device=device)
        self.max_error = torch.zeros_like(self.max_discarded)
        self.limited = torch.zeros((), dtype=torch.long, device=device)
        self.max_rank = 1

    def _split(self, matrix, tolerance):
        u, s, vh, loss = _svd(matrix, self.chi_max, tolerance)
        self.max_rank = max(self.max_rank, s.shape[-1])
        if self.chi_max is not None:
            self.limited += torch.count_nonzero(loss > tolerance**2)
        self.max_discarded = torch.maximum(self.max_discarded, loss.max())
        return u, s, vh, loss

    def __call__(self, cores, *, operator_error=0., spatial=None):
        if paired_axis(cores) is not None:
            return cores
        # Right QR first makes the singular-value tails refer to the whole state.
        cores = list(cores)
        for site in range(3, 0, -1):
            b, left, dim, right = cores[site].shape
            matrix = cores[site].reshape(b, left, dim * right)
            q, r = torch.linalg.qr(matrix.mH)
            cores[site] = q.mH.reshape(b, q.shape[-1], dim, right)
            previous = cores[site - 1]
            if spatial is None:
                cores[site - 1] = torch.einsum('blpi,bij->blpj', previous, r.mH)
            else:
                # Absorb the right QR before expanding this site's operator
                # bond. The large, unrounded MPO-times-MPS train is implicit.
                factor = spatial[site - 1]
                transfer = r.mH.reshape(b, previous.shape[-1], factor.shape[-1], q.shape[-1])
                merged = torch.einsum('blpr,brvs->blpvs', previous, transfer)
                merged = torch.einsum('blpvs,upv->blups', merged, factor)
                cores[site - 1] = merged.reshape(b, -1, previous.shape[2], q.shape[-1])
        # Orthogonal TT-SVD cuts share one relative norm budget per compression.
        budget = (self.tolerance - operator_error) / (1. + operator_error)
        cut_tolerance = budget / (len(cores) - 1)**.5
        discarded = self.max_discarded.new_zeros(cores[0].shape[0])
        for site in range(3):
            b, left, dim, right = cores[site].shape
            u, s, vh, loss = self._split(cores[site].reshape(b, left * dim, right), cut_tolerance)
            rank = s.shape[-1]
            cores[site] = u.reshape(b, left, dim, rank)
            cores[site + 1] = torch.einsum('bij,bjpr->bipr', s[..., None] * vh,
                                            cores[site + 1])
            discarded += (1. - discarded) * loss
        error = operator_error + (1. + operator_error) * discarded.max().sqrt()
        self.max_error = torch.maximum(self.max_error, error)
        return cores

    def adjacent_kick(self, cores, phase):
        """Apply a dense diagonal on the last pair with a single Schmidt cut."""
        x, y, z, internal = cores
        b, nx, rx = x.shape[0], x.shape[2], x.shape[-1]
        q, r = torch.linalg.qr(x.reshape(b, nx, rx))
        x = q[:, None]
        y = torch.einsum('bij,bjpr->bipr', r, y)
        _, left, ny, right = y.shape
        q, r = torch.linalg.qr(y.reshape(b, left * ny, right))
        y = q.reshape(b, left, ny, q.shape[-1])
        z = torch.einsum('bij,bjpr->bipr', r, z)
        _, left, nz, bond = z.shape
        width = internal.shape[2]
        pair = (z.reshape(b, left * nz, bond) @ internal[..., 0]).reshape(b, left, nz, width)
        pair = pair * phase
        u, s, vh, loss = self._split(pair.reshape(b, left * nz, width), self.tolerance)
        self.max_error = torch.maximum(self.max_error, loss.max().sqrt())
        return [x, y, u.reshape(b, left, nz, -1), (s[..., None] * vh)[..., None]]


def add(a, b):
    """Exact sum via direct sums of the interior bonds."""
    if paired_axis(a) is not None:
        if any(left is not right for left, right in zip(a[:3], b[:3])):
            raise ValueError('Only a shared product factor can be taken outside a sum')
        return [*a[:3], a[3] + b[3]]
    cores = [torch.cat((a[0], b[0]), dim=-1)]
    for left, right in zip(a[1:3], b[1:3]):
        cores.append(torch.cat((pad(left, (0, right.shape[-1])),
                                pad(right, (left.shape[-1], 0))), dim=1))
    cores.append(torch.cat((a[3], b[3]), dim=1))
    return cores


def diagonal(cores, factors, compress, *, operator_error=0.):
    """Apply a diagonal operator in TT form. None denotes a one-site identity."""
    zipped = list(cores)
    needs_compression = False
    for site, factor in enumerate(factors):
        if factor is None:
            continue
        op_left, dim, op_right = factor.shape
        core = zipped[site]
        if op_left == op_right == 1:
            if core is None:
                zipped[3] = zipped[3] * factor[0, :, 0][None, :, None, None]
            else:
                zipped[site] = core * factor[None]
            continue
        batch, left, _, right = core.shape
        value = torch.einsum('blpr,upv->bluprv', core, factor)
        zipped[site] = value.reshape(batch, left * op_left, dim, right * op_right)
        needs_compression = True
    if needs_compression:
        return compress(zipped, operator_error=operator_error) if operator_error else compress(zipped)
    return zipped


def axis_column_factors(table, slots, axis, shape, budget):
    """Use a smaller TT only when its pointwise phase error is certified."""
    rows, columns = table.shape
    if columns == 1:
        factors = tuple(table.reshape(1, -1, 1) if a == axis else None for a in range(4))
        return factors, 0., 0.
    rank = min(rows, columns)
    residual = discarded = 0.
    if budget > 0.:
        u, s, vh, loss = _svd(table, None, budget / (rows * columns)**.5)
        if len(s) < rank:
            left = u * s
            # The operator is diagonal, so the largest entry error is
            # also its operator-norm error on any state.
            measured = float((left @ vh - table).abs().max())
            if measured <= budget:
                rank, residual, discarded = len(s), measured, float(loss)
                axis_factor, last = left, vh[:, slots]
    identity = torch.eye(rank, dtype=table.dtype, device=table.device)
    if rank == min(rows, columns):
        axis_factor, last = (table, identity[:, slots]) if columns <= rows else (identity, table[:, slots])
    factors = [None] * axis + [axis_factor.unsqueeze(0)]
    factors.extend(identity[:, None, :].expand(rank, d, rank) for d in shape[axis + 1:])
    factors.append(last[..., None])
    return tuple(factors), residual, discarded


def tensor_train(array):
    """Factor a fixed tensor at numerical rank, independent of state truncation."""
    dims = array.shape
    rest = array
    rank = 1
    factors = []
    discarded = array.real.new_zeros(())
    roundoff = torch.finfo(array.real.dtype).eps * max(dims)
    for dim in dims[:-1]:
        u, s, vh, loss = _svd(rest.reshape(rank * dim, -1), None, roundoff)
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
        if old is None:
            merged.append(None)
            continue
        left = max(old.shape[1], new.shape[1])
        right = max(old.shape[-1], new.shape[-1])
        full = pad(old, (0, right - old.shape[-1], 0, 0, 0, left - old.shape[1]))
        new = pad(new, (0, right - new.shape[-1], 0, 0, 0, left - new.shape[1]))
        full.index_copy_(0, rows, new)
        merged.append(full)
    return merged
