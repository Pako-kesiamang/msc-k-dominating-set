"""
Generate all connected graphs (exhaustive, non-isomorphic enumeration).
Extracted from: khakhalin/Sketches  classic/generate_all_graphs.ipynb

For a given NV it builds EVERY graph on NV nodes, then keeps those that are
(1) connected and (2) not isomorphic to one already seen.

Complexity is O(exp(NV^2)) -- it enumerates all 2^C(NV,2) edge subsets:
    NV=5  -> instant        NV=6  -> ~112 graphs, seconds
    NV=7  -> ~853 graphs, minutes    NV=8 -> hours    NV=9 -> ~a week
    NV=50 -> 2^1225 (a 369-digit number) subsets -> NOT possible (MemoryError).
So keep NV small (<= 7).
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def plot_graphs(graphs, figsize=14, dotsize=20):
    """Plot a lot of graphs from an array of graphs.
    Each graph is a list of edges; each edge is a tuple."""
    n = len(graphs)
    fig = plt.figure(figsize=(figsize, figsize))
    fig.patch.set_facecolor('white')  # no transparent background, so copy/paste works
    k = int(np.sqrt(n))
    for i in range(n):
        plt.subplot(k + 1, k + 1, i + 1)
        g = nx.Graph()
        for e in graphs[i]:
            g.add_edge(e[0], e[1])
        nx.draw_kamada_kawai(g, node_size=dotsize)
        print('.', end='')
    print()


def make_graphs(n=2, i=None, j=None):
    """Make all graphs recursively, by either including or skipping each edge.
    Edges are produced in lexicographical order by construction."""
    out = []
    if i is None:  # first call
        out = [[(0, 1)] + r for r in make_graphs(n=n, i=0, j=1)]
    elif j < n - 1:
        out += [[(i, j + 1)] + r for r in make_graphs(n=n, i=i, j=j + 1)]
        out += [r for r in make_graphs(n=n, i=i, j=j + 1)]
    elif i < n - 1:
        out = make_graphs(n=n, i=i + 1, j=i + 1)
    else:
        out = [[]]
    return out


def perm(n, s=None):
    """All permutations of n elements."""
    if s is None:
        return perm(n, tuple(range(n)))
    if not s:
        return [[]]
    return [[i] + p for i in s for p in perm(n, tuple([k for k in s if k != i]))]


def permute(g, n):
    """All isomorphic codes for a graph, as hashable sorted edge tuples."""
    ps = perm(n)
    out = set()
    for p in ps:
        out.add(tuple(sorted([(p[i], p[j]) if p[i] < p[j] else (p[j], p[i]) for i, j in g])))
    return list(out)


def connected(g):
    """Check if the graph is fully connected, with Union-Find."""
    nodes = set([i for e in g for i in e])
    roots = {node: node for node in nodes}

    def _root(node, depth=0):
        if node == roots[node]:
            return (node, depth)
        return _root(roots[node], depth + 1)

    for i, j in g:
        ri, di = _root(i)
        rj, dj = _root(j)
        if ri == rj:
            continue
        if di <= dj:
            roots[ri] = rj
        else:
            roots[rj] = ri
    return len(set([_root(node)[0] for node in nodes])) == 1


def filter(gs, target_nv):
    """Keep only graphs that have exactly target_nv nodes, are connected, and
    are not isomorphic to one already kept."""
    mem = set()
    gs2 = []
    for g in gs:
        nv = len(set([i for e in g for i in e]))
        if nv != target_nv:
            continue
        if not connected(g):
            continue
        if tuple(g) not in mem:
            gs2.append(g)
            mem |= set(permute(g, target_nv))
    return gs2


def main():
    # quick sanity checks
    assert connected([(0, 1), (0, 2), (1, 3)])
    assert not connected([(0, 1), (2, 3)])

    # ────────────────────────────────────────────────────────────────
    #  CHANGE NV HERE.  Feasible up to ~7. 8 = hours. 50 is impossible.
    # ────────────────────────────────────────────────────────────────
    NV = 8

    print('Building...')
    gs = make_graphs(NV)
    print('Filtering...')
    gs = filter(gs, NV)
    print(f'Found {len(gs)} distinct connected graphs on {NV} nodes. Drawing...')
    plot_graphs(gs, figsize=14, dotsize=20)
    plt.show()


if __name__ == '__main__':
    main()
