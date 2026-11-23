"""Connected components of the single-atom Sambe coupling graph."""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


class ReachableBlocks:
    def __init__(self, operators, dim):
        edges = []
        for _, operator, _ in operators:
            edge = sparse.csr_matrix(operator, dtype=bool, copy=True)
            edge.eliminate_zeros()
            edges.append(edge)

        @lru_cache(maxsize=8)
        def labels(active):
            graph = sparse.csr_matrix((dim, dim), dtype=bool)
            for i in active:
                graph = graph + edges[i]
            return connected_components(graph, directed=False, return_labels=True)[1]

        self.labels = labels

    def close(self, columns, active):
        """Return all components touched by existing support, packed by block."""
        labels = self.labels(active)
        reached = np.unique(labels[columns])
        kept = np.flatnonzero(np.isin(labels, reached))
        order = np.argsort(labels[kept], kind='stable')
        packed = kept[order]
        cuts = np.flatnonzero(np.diff(labels[packed])) + 1
        starts = np.r_[0, cuts]
        stops = np.r_[cuts, len(packed)]
        blocks = tuple(slice(int(lo), int(hi)) for lo, hi in zip(starts, stops) if hi - lo > 1)
        return packed, blocks
