from __future__ import annotations

import random
from collections import OrderedDict

import pytest

from algo_lab.dp import (
    edit_distance,
    knapsack_01,
    longest_increasing_subsequence,
    matrix_chain_order,
)
from algo_lab.graphs import (
    DinicMaxFlow,
    astar,
    bellman_ford,
    dijkstra,
    kruskal_mst,
    tarjan_scc,
    topological_sort_kahn,
)
from algo_lab.structures import FenwickTree, LazySegmentTree, LRUCache, Trie, kmp_search


def test_dp_algorithms() -> None:
    val, chosen = knapsack_01([2, 3, 4, 5], [3, 4, 5, 8], capacity=7)
    assert val == 11
    assert chosen == [0, 3]

    # Differential test LIS vs O(n^2) DP
    rng = random.Random(42)
    arr = [rng.randint(-50, 50) for _ in range(120)]
    lis = longest_increasing_subsequence(arr)
    assert all(lis[i] < lis[i + 1] for i in range(len(lis) - 1))
    dp_n2 = [1] * len(arr)
    for i in range(len(arr)):
        for j in range(i):
            if arr[j] < arr[i]:
                dp_n2[i] = max(dp_n2[i], dp_n2[j] + 1)
    assert len(lis) == max(dp_n2)

    assert edit_distance("kitten", "sitting") == 3
    assert matrix_chain_order([10, 30, 5, 60]) == 4500


def test_graph_algorithms_and_differential_shortest_paths() -> None:
    rng = random.Random(7)
    n = 25
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    edges: list[tuple[int, int, float]] = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.2:
                w = float(rng.randint(1, 20))
                adj[u].append((v, w))
                edges.append((u, v, w))

    d_dijk = dijkstra(n, adj, 0)
    d_bf = bellman_ford(n, edges, 0)
    assert d_dijk == d_bf

    dist_a, path_a = astar(n, adj, 0, n - 1, lambda _: 0.0)
    assert dist_a == d_dijk[n - 1]
    assert path_a[0] == 0 and path_a[-1] == n - 1

    # MST
    mst_w, mst_e = kruskal_mst(4, [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0), (0, 3, 10.0)])
    assert mst_w == 6.0 and len(mst_e) == 3

    # SCC & Topo Sort
    sccs = tarjan_scc(4, [[1], [2], [0, 3], []])
    assert sorted(len(c) for c in sccs) == [1, 3]
    assert topological_sort_kahn(4, [[1, 2], [3], [3], []])[0] == 0
    with pytest.raises(ValueError, match="cycle"):
        topological_sort_kahn(2, [[1], [0]])

    # Dinic Max Flow (classic CLRS network -> max flow 23)
    dinic = DinicMaxFlow(6)
    for u, v, cap in [
        (0, 1, 16), (0, 2, 13), (1, 2, 10), (2, 1, 4), (1, 3, 12),
        (3, 2, 9), (2, 4, 14), (4, 3, 7), (3, 5, 20), (4, 5, 4),
    ]:
        dinic.add_edge(u, v, cap)
    assert dinic.max_flow(0, 5) == 23


def test_data_structures_randomized_differential() -> None:
    rng = random.Random(99)
    n = 60
    naive = [rng.randint(-10, 10) for _ in range(n)]
    seg = LazySegmentTree(naive)
    fen = FenwickTree(n)
    for i, v in enumerate(naive):
        fen.add(i, v)

    for _ in range(200):
        lo = rng.randint(0, n - 1)
        hi = rng.randint(lo, n - 1)
        delta = rng.randint(-5, 5)
        seg.range_add(lo, hi, delta)
        for i in range(lo, hi + 1):
            naive[i] += delta
            fen.add(i, delta)
        ql = rng.randint(0, n - 1)
        qr = rng.randint(ql, n - 1)
        expected = sum(naive[ql : qr + 1])
        assert seg.range_sum(ql, qr) == expected
        assert fen.range_sum(ql, qr) == expected

    # KMP vs naive substring search
    text = "ababcabcabababdababc"
    pat = "ababc"
    expected_pos = [i for i in range(len(text)) if text.startswith(pat, i)]
    assert kmp_search(text, pat) == expected_pos

    # Trie
    trie = Trie()
    for w in ["quant", "quantum", "qubit", "qubo"]:
        trie.insert(w)
    assert trie.search("quantum") and not trie.search("quan")
    assert trie.starts_with("qub") == ["qubit", "qubo"]

    # Differential LRU Cache vs OrderedDict
    cap = 12
    lru = LRUCache(cap)
    ref: OrderedDict[int, int] = OrderedDict()
    for step in range(500):
        k = rng.randint(0, 25)
        if rng.random() < 0.5:
            got = lru.get(k)
            if k in ref:
                ref.move_to_end(k)
                assert got == ref[k]
            else:
                assert got == -1
        else:
            lru.put(k, step)
            if k in ref:
                ref.move_to_end(k)
            ref[k] = step
            if len(ref) > cap:
                ref.popitem(last=False)
