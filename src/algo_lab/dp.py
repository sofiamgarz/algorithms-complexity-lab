from __future__ import annotations

from bisect import bisect_left


def knapsack_01(weights: list[int], values: list[int], capacity: int) -> tuple[int, list[int]]:
    """0/1 Knapsack in O(n * capacity) returning (max_value, chosen_indices)."""
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for c in range(capacity + 1):
            row_cur[c] = row_prev[c]
            if w <= c:
                cand = row_prev[c - w] + v
                if cand > row_cur[c]:
                    row_cur[c] = cand

    chosen: list[int] = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    chosen.reverse()
    return dp[n][capacity], chosen


def longest_increasing_subsequence(nums: list[int]) -> list[int]:
    """Strictly increasing subsequence in O(n log n) via patience sorting + parent pointers."""
    if not nums:
        return []
    tails: list[int] = []
    tail_indices: list[int] = []
    parent = [-1] * len(nums)

    for i, x in enumerate(nums):
        pos = bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
            tail_indices.append(i)
        else:
            tails[pos] = x
            tail_indices[pos] = i
        if pos > 0:
            parent[i] = tail_indices[pos - 1]

    res: list[int] = []
    idx = tail_indices[-1]
    while idx != -1:
        res.append(nums[idx])
        idx = parent[idx]
    res.reverse()
    return res


def edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance in O(nm) time and O(min(n, m)) space."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def matrix_chain_order(dims: list[int]) -> int:
    """Minimum scalar multiplications for matrices of shape (dims[i], dims[i+1]) in O(n^3)."""
    n = len(dims) - 1
    if n <= 1:
        return 0
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = 10**18
            for k in range(i, j):
                cost = dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if cost < best:
                    best = cost
            dp[i][j] = best
    return dp[0][n - 1]
