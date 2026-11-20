"""Exact sparse MPOs for finite-range, periodic two-site Hamiltonians.

At a virtual cut the crossing pairs form a bipartite graph of left and
right (site, operator) endpoints. A vertex cover shares all terms ending
at the same endpoint. We choose the canonical minimum cover by alternating
reachability from unmatched left vertices.

Advancing the cut deletes right vertices and adds left vertices. The
canonical reachable set is the smallest source side among minimum cuts:
it grows on the common vertices as source edges are added and sink edges
removed. Thus a term can start in a left endpoint, make one transition
to a right endpoint (putting its coefficient there), and finish at its
actual right site. A term may also start or finish without changing
endpoint representation. This construction does not fit or truncate any
coefficient, and every transfer occurs on the exact finite support.
"""
from collections import defaultdict, deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


# Preserve every endpoint, even I, so an open segment has precisely the
# same boundary terms as the original model. Merge only operator aliases.
_OP = {'I': 'Id', 'N': 'Nhat', 'X': 'SX', 'Y': 'SY', 'Z': 'SZ'}

_START = ('start', 0, '')
_END = ('stop', 0, '')


def _coefficients(spec):
    """Aggregate identical oriented terms without changing their support."""
    n = len(spec['cell'])
    onsite, pairs = defaultdict(complex), defaultdict(complex)
    for t in spec['terms']:
        c = t['coeff']
        if t['kind'] == 'onsite':
            op = _OP.get(t['op'], t['op'])
            onsite[t['site'], op] += c
            continue
        i, j = t['i'], t['j'] + t['dx'] * n
        oi, oj = (_OP.get(t[key], t[key]) for key in ('op_i', 'op_j'))
        pairs[i, j, oi, oj] += c
    return ({k: c for k, c in onsite.items() if c},
            {k: c for k, c in pairs.items() if c})


def _crossing(cut, outgoing, span):
    n = len(outgoing)
    return [((i, oi), (i + distance, oj), c)
            for i in range(cut - span, cut)
            for distance, oi, oj, c in outgoing[i % n]
            if i + distance >= cut]


def _minimum_cover(edges):
    left = sorted({i for i, _, _ in edges})
    right = sorted({j for _, j, _ in edges})
    if not edges:
        return set(), set()
    li, rj = ({vertex: index for index, vertex in enumerate(vertices)}
              for vertices in (left, right))
    rows = [li[i] for i, _, _ in edges]
    cols = [rj[j] for _, j, _ in edges]
    graph = csr_matrix((np.ones(len(edges), dtype=np.int8), (rows, cols)),
                       shape=(len(left), len(right)))
    row_match = maximum_bipartite_matching(graph, perm_type='column')
    col_match = np.full(len(right), -1, int)
    occupied = np.flatnonzero(row_match >= 0)
    col_match[row_match[occupied]] = occupied
    reached_left = row_match < 0
    reached_right = np.zeros(len(right), bool)
    queue = deque(np.flatnonzero(reached_left))
    while queue:
        r = queue.popleft()
        for col in graph.indices[graph.indptr[r]:graph.indptr[r+1]]:
            if reached_right[col] or row_match[r] == col:
                continue
            reached_right[col] = True
            partner = col_match[col]
            if partner >= 0 and not reached_left[partner]:
                reached_left[partner] = True
                queue.append(partner)
    return ({v for v, reached in zip(left, reached_left) if not reached},
            {v for v, reached in zip(right, reached_right) if reached})


def _states(cover, site, operators):
    from tenpy.linalg import np_conserved as npc

    chargeinfo = site.leg.chinfo

    def charge(state):
        tag, _, op = state
        if state in (_START, _END):
            return tuple(chargeinfo.make_valid())
        q = operators[op].qtotal
        return tuple(chargeinfo.make_valid(q if tag == 'left' else -q))

    vertices = [_START, _END, *(('left', *v) for v in cover[0]),
                *(('right', *v) for v in cover[1])]
    # Equal virtual charges must be contiguous for inexpensive contractions.
    # Keep START/END at the ends of the q=0 block.
    order = {'start': 0, 'left': 1, 'right': 2, 'stop': 3}
    states = sorted(vertices, key=lambda s: (charge(s), order[s[0]], s[1], s[2]))
    leg = npc.LegCharge.from_qflat(chargeinfo, np.asarray([charge(s) for s in states], int)).bunch()[1]
    return {s: i for i, s in enumerate(states)}, leg


def _tensor(k, before, after, before_states, after_states, edges, incoming, onsite, site, matrices):
    from tenpy.linalg import np_conserved as npc

    left, right = before
    new_left, new_right = after
    (li, leg_l), (rj, leg_r) = before_states, after_states
    data = np.zeros((len(li), len(rj), site.dim, site.dim), dtype=complex)

    def add(i, j, op, c=1.):
        data[li[i], rj[j]] += c * matrices[op]

    add(_START, _START, 'Id')
    add(_END, _END, 'Id')
    for op in matrices:
        if (c := onsite.get((k, op))):
            add(_START, _END, op, c)
    for v in left & new_left:
        add(('left', *v), ('left', *v), 'Id')
    for v in right & new_right:
        add(('right', *v), ('right', *v), 'Id')
    for j, op in right:
        if j == k:
            add(('right', j, op), _END, op)
    for i, op in new_left:
        if i == k:
            add(_START, ('left', i, op), op)
    for i, j, c in edges:
        # A live left endpoint takes priority over the right cover when
        # both are present. Once it drops, the edge switches to the right.
        if i in left and j[0] == k:
            add(('left', *i), _END, j[1], c)
        elif i in left and i not in new_left:
            if j not in new_right:
                raise RuntimeError('inconsistent vertex covers in periodic MPO')
            add(('left', *i), ('right', *j), 'Id', c)
        elif j[0] != k and i not in left and i in new_left:
            raise RuntimeError('periodic MPO left endpoint reappeared after handoff')
    for distance, oi, oj, c in incoming:
        if (k, oi) not in new_left:
            add(_START, ('right', k + distance, oj), oi, c)
    labels = ['wL', 'wR', 'p', 'p*']
    tensor = npc.Array.from_ndarray(data, [leg_l, leg_r.conj(), site.leg, site.leg.conj()],
                                    labels=labels, qtotal=site.leg.chinfo.make_valid(),
                                    cutoff=0., raise_wrong_sector=True)
    tensor.ipurge_zeros(cutoff=0.)
    # Supply the same connection graph as TeNPy's iterative initializer.
    # Only slice operator blocks that can pass its norm test.
    graph = {}
    for i, j in np.argwhere(np.any(data != 0, axis=(2, 3))):
        op = tensor[i, j]
        if npc.norm(op) > 1.e-12:
            graph[i, j] = op
    return tensor, graph


def compile_two_body_mpo(spec, sites, *, mps_unit_cell_width=None):
    """Compile normalized EL iDMRG terms as a TeNPy MPO; return MPO and diagnostics."""
    from tenpy.networks.mpo import MPO

    n = len(sites)
    onsite, pairs = _coefficients(spec)
    outgoing = [[] for _ in sites]
    for (i, j, oi, oj), c in pairs.items():
        outgoing[i].append((j - i, oi, oj, c))
    span = max((j - i for i, j, _, _ in pairs), default=0)
    crossings = [_crossing(k, outgoing, span) for k in range(n)]
    covers = [_minimum_cover(edges) for edges in crossings]
    # The last bond is the first, with absolute endpoints shifted by one cell.
    covers.append(tuple({(i+n, op) for i, op in side} for side in covers[0]))
    used = {'Id', *(op for _, op in onsite), *(oi for _, _, oi, _ in pairs),
            *(oj for _, _, _, oj in pairs)}
    operators = [{op: site.get_op(op) for op in used} for site in sites]
    virtual = [_states(cover, sites[k % n], operators[k % n]) for k, cover in enumerate(covers)]
    tensors = []
    graph = []
    for k, site in enumerate(sites):
        matrices = {op: value.to_ndarray() for op, value in operators[k].items()}
        tensor, connections = _tensor(k, covers[k], covers[k+1], virtual[k], virtual[k+1],
                                      crossings[k], outgoing[k], onsite, site, matrices)
        tensors.append(tensor)
        graph.append(connections)
    ids_l = [m[_START] for m, _ in virtual]
    ids_r = [m[_END] for m, _ in virtual]
    mpo = MPO(sites, tensors, bc='infinite', IdL=ids_l, IdR=ids_r, max_range=span,
              mps_unit_cell_width=mps_unit_cell_width)
    mpo._graph = graph
    return mpo, dict(method='exact_sparse', bond_dimensions=tuple(len(m) for m, _ in virtual[:-1]),
                     max_bond_dimension=max(len(m) for m, _ in virtual[:-1]),
                     range_sites=span, canonical_pair_terms=len(pairs),
                     coefficient_truncation=False)
