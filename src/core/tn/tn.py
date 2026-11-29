"""Clean MPS/MPO primitives with machine-precision application and certified
truncation.  No array of size N*K is ever formed.

Conventions: an MPS core is (left bond, physical, right bond); an MPO core is
(left bond, physical_out, physical_in, right bond).  ``compress`` keeps the
state in left-orthonormal / right-orthonormal fashion and reports the discarded
weight (tail of the squared singular-value spectrum / total).
"""
import numpy as np


def svd_truncate(mat, chi_max, truncerr):
    """SVD with EL's rule: keep = #{tail[:limit-1] > eps^2 * sum} + 1."""
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    w = s ** 2
    total = float(w.sum())
    tail = np.concatenate((np.cumsum(w[::-1])[::-1][1:], np.zeros(1)))
    limit = min(int(chi_max), s.size)
    if truncerr > 0 and limit > 1:
        keep = int(np.sum(tail[:limit - 1] > truncerr ** 2 * total)) + 1
    else:
        keep = limit
    keep = max(1, min(keep, limit))
    disc = float(tail[keep - 1] / max(total, 1e-300))
    return u[:, :keep], s[:keep], vh[:keep], keep, disc


def right_orthonormalize(cores):
    """Right-to-left RQ sweep: cores[k] becomes right-orthonormal."""
    cores = [np.asarray(c, complex) for c in cores]
    for i in range(len(cores) - 1, 0, -1):
        l, d, r = cores[i].shape
        q, rr = np.linalg.qr(cores[i].reshape(l, d * r).T)   # (d*r, k), (k, l)
        k = q.shape[1]
        cores[i] = q.T.reshape(k, d, r)                       # rows orthonormal
        cores[i - 1] = np.einsum('apb,bc->apc', cores[i - 1], rr.T)
    return cores


def compress(cores, chi_max=64, truncerr=1e-12):
    """Certified MPS compression: right-orthonormalize, then SVD left-to-right.

    Returns (new_cores, discarded_weight).
    """
    cores = right_orthonormalize(cores)
    out, disc = [], 0.0
    r = 1
    for k, c in enumerate(cores):
        l, d, rr = c.shape
        mat = c.reshape(l * d, rr)
        u, s, vh, keep, de = svd_truncate(mat, chi_max, truncerr)
        disc += de
        if k < len(cores) - 1:
            out.append(u.reshape(l, d, keep))
            cores[k + 1] = np.einsum('ab,bpc->apc', (s[:, None] * vh), cores[k + 1])
        else:
            # last site: the singular values have nowhere to go -- keep them
            out.append((u * s[None, :]).reshape(l, d, keep))
    return out, disc


def mpo_apply(mps, W, chi_max=64, truncerr=1e-12):
    """Apply an MPO to an MPS: zip, then certified SVD compression."""
    cores = []
    for a, w in zip(mps.tensors, W):
        m = np.einsum('bpi,upqv->buqiv', a, w, optimize=True)
        # (leftA, leftW, d_out, rightA, rightW) -> (left, d_out, right)
        cores.append(m.reshape(m.shape[0] * m.shape[1], m.shape[2],
                               m.shape[3] * m.shape[4]))
    return compress(cores, chi_max, truncerr)


def core_bytes(cores):
    return int(sum(np.asarray(c).nbytes for c in cores))


# ======================================================================
# 4-site MPS state (k-space gauge)
# ======================================================================
class MPS4:
    def __init__(self, tensors, chi_max=32, truncerr=1e-6, normalize=True):
        self.tensors = [np.asarray(t, complex) for t in tensors]
        if len(self.tensors) != 4:
            raise ValueError('MPS4 needs four sites (x,y,z,c)')
        self.chi_max, self.truncerr = int(chi_max), float(truncerr)
        self.center = 3
        self.move_center(0)
        if normalize:
            nrm = np.linalg.norm(self.tensors[0])
            if nrm <= 0:
                raise ValueError('zero-norm MPS')
            self.tensors[0] /= nrm
        self.discarded_weight = 0.0
        self.max_chi = max(t.shape[2] for t in self.tensors)

    def _svd_split(self, mat, nrm2, keep_norm=True):
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        w = s ** 2
        # tail[k] = sum_{j>k} w_j ; length len(s), tail[-1] = 0.
        tail = np.concatenate((np.cumsum(w[::-1])[::-1][1:], np.zeros(1)))
        limit = min(self.chi_max, s.size)
        keep = limit
        if self.truncerr > 0 and limit > 1:
            # EL rule: keep = #{tail[:limit-1] > eps² * total} + 1
            keep = int(np.sum(tail[:limit - 1] > self.truncerr ** 2 * w.sum())) + 1
        self.discarded_weight += float(tail[keep - 1] / max(w.sum(), 1e-300))
        if keep_norm:
            return u[:, :keep], s[:keep], vh[:keep], keep
        return u[:, :keep], s[:keep] / np.linalg.norm(s[:keep]), vh[:keep], keep

    def move_center(self, target):
        while self.center < target:
            i = self.center
            dl, d, dr = self.tensors[i].shape
            q, r = np.linalg.qr(self.tensors[i].reshape(dl * d, dr), mode='reduced')
            self.tensors[i] = q.reshape(dl, d, q.shape[1])
            self.tensors[i + 1] = np.einsum('ab,bpc->apc', r, self.tensors[i + 1])
            self.center += 1
        while self.center > target:
            i = self.center
            dl, d, dr = self.tensors[i].shape
            # Move orthogonality centre from i to i-1.  Site i is currently
            # left-orthonormal; reshape (dl, d*dr) and SVD so the singular
            # values + U are absorbed into site i-1 and Vh stays at site i
            # (right-orthonormal).  SVD is exact and norm-preserving.
            M = self.tensors[i].reshape(dl, d * dr)
            U, s, Vh = np.linalg.svd(M, full_matrices=False)
            L = U * s[None, :]                         # (dl, k)
            self.tensors[i] = Vh.reshape(len(s), d, dr)
            self.tensors[i - 1] = np.einsum('apb,bc->apc', self.tensors[i - 1], L)
            self.center -= 1

    def apply_one(self, site, gate):
        self.tensors[site] = np.einsum('pq,aqb->apb', np.asarray(gate, complex),
                                        self.tensors[site])

    def apply_diag_site(self, site, factor):
        self.tensors[site] = self.tensors[site] * np.asarray(factor, complex)[None, :, None]

    def norm(self):
        if self.center != 0:
            self.move_center(0)
        return float(np.linalg.norm(self.tensors[0]))

    def to_dense(self):
        psi = self.tensors[0]
        for t in self.tensors[1:]:
            psi = np.tensordot(psi, t, axes=(psi.ndim - 1, 0))
        return psi[0, ..., 0].reshape([t.shape[1] for t in self.tensors])

    @classmethod
    def from_dense(cls, psi, chi_max=32, truncerr=1e-6):
        psi = np.asarray(psi, complex)
        nrm2 = float(np.sum(np.abs(psi) ** 2))
        sh = psi.shape
        obj = cls.__new__(cls)
        obj.chi_max, obj.truncerr = int(chi_max), float(truncerr)
        obj.discarded_weight, obj.max_chi = 0.0, 1
        cores, rest, r = [], psi.reshape(sh[0], -1), 1
        for i in range(len(sh) - 1):
            rest = rest.reshape(r * sh[i], -1)
            u, s, vh, keep = obj._svd_split(rest, nrm2)
            cores.append(u.reshape(r, sh[i], keep))
            rest = s[:, None] * vh
            r = keep
        cores.append(rest.reshape(r, sh[-1], 1))
        obj.tensors = cores
        obj.center = 3
        obj.move_center(0)
        return obj

    def copy(self):
        c = MPS4.__new__(MPS4)
        c.tensors = [t.copy() for t in self.tensors]
        c.chi_max, c.truncerr, c.center = self.chi_max, self.truncerr, self.center
        c.discarded_weight, c.max_chi = self.discarded_weight, self.max_chi
        return c


def profile_tt(profile, eps=1e-10):
    """TT-SVD of a complex 3-D profile -> cores [(rL,d,rR)] (length 3)."""
    sh = profile.shape
    rest = np.asarray(profile, complex).reshape(sh[0], -1)
    r, cores = 1, []
    for a in range(2):
        rest = rest.reshape(r * sh[a], -1)
        U, s, Vh = np.linalg.svd(rest, full_matrices=False)
        s2 = s ** 2
        tail = np.concatenate((np.cumsum(s2[::-1])[::-1][1:], np.zeros(1)))
        keep = int(np.sum(tail > eps ** 2 * s2.sum())) + 1 if s2.sum() > 0 else 1
        cores.append(U[:, :keep].reshape(r, sh[a], keep))
        rest = s[:keep, None] * Vh[:keep]
        r = keep
    cores.append(rest.reshape(r, sh[2], 1))
    return cores
