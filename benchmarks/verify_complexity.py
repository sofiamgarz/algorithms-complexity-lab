from __future__ import annotations

import random
import time

import numpy as np

from algo_lab.dp import longest_increasing_subsequence
from algo_lab.graphs import dijkstra
from algo_lab.structures import LazySegmentTree, LRUCache, kmp_search


def fit_scaling_exponent(sizes: list[int], times: list[float]) -> float:
    return float(np.polyfit(np.log(sizes), np.log(times), 1)[0])


def main() -> None:
    rng = random.Random(42)

    ns = [2_000, 4_000, 8_000, 16_000, 32_000]
    t_lis = []
    for n in ns:
        arr = [rng.randint(0, 100_000) for _ in range(n)]
        t0 = time.perf_counter()
        longest_increasing_subsequence(arr)
        t_lis.append(time.perf_counter() - t0)
    exp_lis = fit_scaling_exponent(ns, t_lis)
    print(f"LIS O(n log n) empirical exponent: {exp_lis:.2f} (n=32k: {t_lis[-1] * 1e3:.2f}ms)")

    kmp_ns = [20_000, 40_000, 80_000, 160_000]
    t_kmp = []
    for n in kmp_ns:
        text = "ab" * (n // 2) + "abc"
        t0 = time.perf_counter()
        kmp_search(text, "abababc")
        t_kmp.append(time.perf_counter() - t0)
    print(f"KMP O(n+m) empirical exponent:     {fit_scaling_exponent(kmp_ns, t_kmp):.2f}")

    vs = [1_000, 2_000, 4_000, 8_000]
    t_dijk = []
    for v in vs:
        adj: list[list[tuple[int, float]]] = [[] for _ in range(v)]
        for u in range(v):
            for _ in range(4):
                adj[u].append((rng.randrange(v), float(rng.randint(1, 100))))
        t0 = time.perf_counter()
        dijkstra(v, adj, 0)
        t_dijk.append(time.perf_counter() - t0)
    exp_dijk = fit_scaling_exponent(vs, t_dijk)
    print(f"Dijkstra O((V+E)logV) exponent:    {exp_dijk:.2f} (V=8k: {t_dijk[-1] * 1e3:.2f}ms)")

    seg = LazySegmentTree([0] * 100_000)
    t0 = time.perf_counter()
    for _ in range(10_000):
        lo = rng.randint(0, 99_000)
        seg.range_add(lo, lo + 500, 3)
        seg.range_sum(lo, lo + 500)
    dt_seg = (time.perf_counter() - t0) * 1e3
    print(f"Lazy Segment Tree (20k range ops on N=100k): {dt_seg:.2f} ms")

    lru = LRUCache(4096)
    t0 = time.perf_counter()
    for i in range(200_000):
        k = i % 8192
        if i & 1:
            lru.get(k)
        else:
            lru.put(k, i)
    dt_py = time.perf_counter() - t0
    print(f"Python LRU Cache throughput:       {200_000 / dt_py / 1e6:.2f}M ops/sec")


if __name__ == "__main__":
    main()
