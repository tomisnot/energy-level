"""Shared exact charge-block contractions for two-site iDMRG Lanczos."""
from collections import defaultdict

import numpy as np


class TwoSiteBlocks:
    _LEFT = ['(vR*.p0)', 'wR', '(vR.p0*)']
    _RIGHT = ['wL', '(p1*.vL)', '(p1.vL*)']

    def __init__(self, effective, guess):
        # TeNPy already hands over these leg orders; transposing would copy the
        # whole (chi, W, chi) environment (8.5 MB at chi=48/W=230) for nothing.
        self.left = effective.LHeff
        if list(self.left.get_leg_labels()) != self._LEFT:
            self.left = self.left.transpose(self._LEFT)
        self.right = effective.RHeff
        if list(self.right.get_leg_labels()) != self._RIGHT:
            self.right = self.right.transpose(self._RIGHT)
        self.left.legs[1].test_contractible(self.right.legs[0])
        self.left.legs[2].test_contractible(guess.legs[0])
        self.right.legs[1].test_contractible(guess.legs[1])
        self.left.legs[0].test_equal(guess.legs[0])
        self.right.legs[2].test_equal(guess.legs[1])
        self.dtype = np.result_type(guess.dtype, self.left.dtype, self.right.dtype)

        self.blocks = {}
        self.size = 0
        l_leg, r_leg = guess.legs
        for i, rows in enumerate(l_leg.get_block_sizes()):
            for j, cols in enumerate(r_leg.get_block_sizes()):
                charge = guess.chinfo.make_valid(l_leg.get_charge(i) + r_leg.get_charge(j))
                if np.array_equal(charge, guess.qtotal):
                    self.blocks[i, j] = slice(self.size, self.size + rows * cols), (rows, cols)
                    self.size += rows * cols

    def products(self, convert):
        """Match the MPO channels once and prepare contiguous GEMM operands."""
        left, right = self.left, self.right
        by_left_input = defaultdict(list)
        by_right_input = defaultdict(list)
        for index, (out_left, link, in_left) in enumerate(left._qdata):
            by_left_input[in_left].append((link, out_left, index))
        for index, (link, in_right, out_right) in enumerate(right._qdata):
            by_right_input[in_right, link].append((out_right, index))

        left_matrices, right_matrices = {}, {}
        for (in_left, in_right), (source, shape) in self.blocks.items():
            rows, cols = shape
            for link, out_left, li in by_left_input[in_left]:
                for out_right, ri in by_right_input[in_right, link]:
                    target, out_shape = self.blocks[out_left, out_right]
                    out_rows, out_cols = out_shape
                    # Compare the two GEMM orders, factoring out the common MPO width.
                    reverse = rows * out_cols * (cols + out_rows) < out_rows * cols * (rows + out_cols)
                    l_key, r_key = (li, reverse), (ri, reverse)
                    if l_key not in left_matrices:
                        a = left._data[li]
                        a = a.transpose(1, 2, 0) if reverse else a
                        left_matrices[l_key] = convert(a.reshape(-1, a.shape[-1]))
                    if r_key not in right_matrices:
                        b = right._data[ri]
                        b = b.transpose(2, 0, 1) if reverse else b
                        right_matrices[r_key] = convert(b.reshape(-1, b.shape[-1]))
                    if reverse:
                        yield source, shape, target, out_shape, right_matrices[r_key], left_matrices[l_key], True
                    else:
                        yield source, shape, target, out_shape, left_matrices[l_key], right_matrices[r_key], False

    def pack(self, theta):
        vector = np.zeros(self.size, dtype=self.dtype)
        for key, block in zip(theta._qdata, theta._data):
            part, _ = self.blocks[tuple(key)]
            vector[part] = block.reshape(-1)
        return vector

    def unpack(self, vector, template):
        theta = template.zeros_like()
        theta.dtype = vector.dtype
        for key, (part, shape) in self.blocks.items():
            theta.get_block(np.array(key, dtype=np.intp), insert=True)[:] = vector[part].reshape(shape)
        return theta


def workspace_size(products):
    return max((first.shape[0] * (shape[0] if reverse else shape[1])
                for _, shape, _, _, first, _, reverse in products), default=0)


class _CpuTwoSiteAction:
    def __init__(self, blocks):
        self.blocks = blocks
        self.products = tuple(self.blocks.products(
            lambda array: np.ascontiguousarray(array, dtype=self.blocks.dtype)))
        self.workspace = np.empty(workspace_size(self.products), dtype=self.blocks.dtype)

    def apply(self, vector):
        out = np.zeros_like(vector)
        for source, shape, target, out_shape, first, second, reverse in self.products:
            incoming = vector[source].reshape(shape)
            outgoing = out[target].reshape(out_shape)
            if reverse:
                incoming, outgoing = incoming.T, outgoing.T
            rows, cols = first.shape[0], incoming.shape[1]
            intermediate = self.workspace[:rows * cols].reshape(rows, cols)
            np.matmul(first, incoming, out=intermediate)
            outgoing += intermediate.reshape(outgoing.shape[0], -1) @ second
        return out

    def matvec(self, theta):
        return self.blocks.unpack(self.apply(self.blocks.pack(theta)), theta)

    def ground_state(self, guess, options):
        from tenpy.linalg.krylov_based import LanczosGroundState
        from tenpy.linalg.np_conserved import inner

        energy, theta, iterations = LanczosGroundState(self, guess, options).run()
        overlap = abs(inner(guess, theta, axes='labels', do_conj=True))
        return energy, theta, iterations, 1. - overlap


def cpu_local_ground_state(effective, guess, options):
    return _CpuTwoSiteAction(TwoSiteBlocks(effective, guess)).ground_state(guess, options)
