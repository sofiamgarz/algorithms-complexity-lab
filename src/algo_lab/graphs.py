from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable


def dijkstra(n: int, adj: list[list[tuple[int, float]]], source: int) -> list[float]:
    """Single-source shortest paths for non-negative weights in O((V + E) log V)."""
    dist = [float("inf")] * n
    dist[source] = 0.0
    pq: list[tuple[float, int]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def astar(
    n: int,
    adj: list[list[tuple[int, float]]],
    source: int,
    goal: int,
    heuristic: Callable[[int], float],
) -> tuple[float, list[int]]:
    """A* shortest path with an admissible heuristic h(u) <= d*(u, goal)."""
    g_score = [float("inf")] * n
    parent = [-1] * n
    g_score[source] = 0.0
    pq: list[tuple[float, int]] = [(heuristic(source), source)]

    while pq:
        _, u = heapq.heappop(pq)
        if u == goal:
            path: list[int] = []
            cur = goal
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return g_score[goal], path

        for v, w in adj[u]:
            cand = g_score[u] + w
            if cand < g_score[v]:
                g_score[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand + heuristic(v), v))

    return float("inf"), []


def bellman_ford(n: int, edges: list[tuple[int, int, float]], source: int) -> list[float]:
    """Shortest paths supporting negative edge weights in O(VE); raises on negative cycle."""
    dist = [float("inf")] * n
    dist[source] = 0.0
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] < float("inf") and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if dist[u] < float("inf") and dist[u] + w < dist[v]:
            raise ValueError("Graph contains a reachable negative-weight cycle.")
    return dist


class DisjointSetUnion:
    """Union-Find with path compression and union by rank (amortized O(alpha(n)))."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def kruskal_mst(
    n: int, edges: list[tuple[int, int, float]]
) -> tuple[float, list[tuple[int, int, float]]]:
    """Minimum Spanning Tree in O(E log E)."""
    dsu = DisjointSetUnion(n)
    mst: list[tuple[int, int, float]] = []
    total = 0.0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if dsu.union(u, v):
            mst.append((u, v, w))
            total += w
    return total, mst


def tarjan_scc(n: int, adj: list[list[int]]) -> list[list[int]]:
    """Tarjan's Strongly Connected Components in O(V + E)."""
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack[v] = True

        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs


def topological_sort_kahn(n: int, adj: list[list[int]]) -> list[int]:
    """Kahn's topological sort in O(V + E); raises ValueError if a cycle exists."""
    indeg = [0] * n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    q = deque(u for u in range(n) if indeg[u] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        raise ValueError("Directed graph contains a cycle.")
    return order


class DinicMaxFlow:
    """Dinic's Maximum Flow algorithm in O(V^2 E) (O(E sqrt(V)) on unit networks)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.graph: list[list[list[int]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        fwd = [v, cap, len(self.graph[v])]
        rev = [u, 0, len(self.graph[u])]
        self.graph[u].append(fwd)
        self.graph[v].append(rev)

    def _dfs(
        self, u: int, t: int, pushed: int, level: list[int], it: list[int]
    ) -> int:
        if u == t or pushed == 0:
            return pushed
        edges = self.graph[u]
        while it[u] < len(edges):
            e = edges[it[u]]
            v, cap, rev_idx = e[0], e[1], e[2]
            if cap > 0 and level[v] == level[u] + 1:
                tr = self._dfs(v, t, min(pushed, cap), level, it)
                if tr > 0:
                    e[1] -= tr
                    self.graph[v][rev_idx][1] += tr
                    return tr
            it[u] += 1
        return 0

    def max_flow(self, s: int, t: int) -> int:
        flow = 0
        while True:
            level = [-1] * self.n
            level[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v, cap, _ in self.graph[u]:
                    if cap > 0 and level[v] == -1:
                        level[v] = level[u] + 1
                        q.append(v)
            if level[t] == -1:
                break

            it = [0] * self.n
            while True:
                pushed = self._dfs(s, t, 10**18, level, it)
                if pushed == 0:
                    break
                flow += pushed
        return flow
