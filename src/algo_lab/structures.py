from __future__ import annotations


class LazySegmentTree:
    """Range-add, range-sum Segment Tree with O(log n) lazy propagation."""

    def __init__(self, data: list[int]) -> None:
        self.n = len(data)
        self.tree = [0] * (4 * max(1, self.n))
        self.lazy = [0] * (4 * max(1, self.n))
        if self.n > 0:
            self._build(1, 0, self.n - 1, data)

    def _build(self, node: int, lo: int, hi: int, data: list[int]) -> None:
        if lo == hi:
            self.tree[node] = data[lo]
            return
        mid = (lo + hi) // 2
        self._build(2 * node, lo, mid, data)
        self._build(2 * node + 1, mid + 1, hi, data)
        self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def _push(self, node: int, lo: int, hi: int) -> None:
        if self.lazy[node] != 0:
            val = self.lazy[node]
            mid = (lo + hi) // 2
            self.tree[2 * node] += val * (mid - lo + 1)
            self.lazy[2 * node] += val
            self.tree[2 * node + 1] += val * (hi - mid)
            self.lazy[2 * node + 1] += val
            self.lazy[node] = 0

    def range_add(self, ql: int, qr: int, delta: int) -> None:
        self._update(1, 0, self.n - 1, ql, qr, delta)

    def _update(self, node: int, lo: int, hi: int, ql: int, qr: int, delta: int) -> None:
        if qr < lo or hi < ql:
            return
        if ql <= lo and hi <= qr:
            self.tree[node] += delta * (hi - lo + 1)
            self.lazy[node] += delta
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        self._update(2 * node, lo, mid, ql, qr, delta)
        self._update(2 * node + 1, mid + 1, hi, ql, qr, delta)
        self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]

    def range_sum(self, ql: int, qr: int) -> int:
        return self._query(1, 0, self.n - 1, ql, qr)

    def _query(self, node: int, lo: int, hi: int, ql: int, qr: int) -> int:
        if qr < lo or hi < ql:
            return 0
        if ql <= lo and hi <= qr:
            return self.tree[node]
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        return self._query(2 * node, lo, mid, ql, qr) + self._query(
            2 * node + 1, mid + 1, hi, ql, qr
        )


class FenwickTree:
    """Binary Indexed Tree supporting O(log n) point updates and prefix sums."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.bit = [0] * (n + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        while i <= self.n:
            self.bit[i] += delta
            i += i & -i

    def prefix_sum(self, idx: int) -> int:
        s = 0
        i = idx + 1
        while i > 0:
            s += self.bit[i]
            i -= i & -i
        return s

    def range_sum(self, left: int, right: int) -> int:
        return self.prefix_sum(right) - (self.prefix_sum(left - 1) if left > 0 else 0)


class Trie:
    """Prefix tree supporting insert, search, and prefix autocomplete."""

    def __init__(self) -> None:
        self._children: dict[str, Trie] = {}
        self._is_end = False

    def insert(self, word: str) -> None:
        node = self
        for ch in word:
            node = node._children.setdefault(ch, Trie())
        node._is_end = True

    def search(self, word: str) -> bool:
        node = self._traverse(word)
        return node is not None and node._is_end

    def starts_with(self, prefix: str) -> list[str]:
        node = self._traverse(prefix)
        if node is None:
            return []
        out: list[str] = []

        def dfs(cur: Trie, buf: list[str]) -> None:
            if cur._is_end:
                out.append("".join(buf))
            for ch in sorted(cur._children):
                buf.append(ch)
                dfs(cur._children[ch], buf)
                buf.pop()

        dfs(node, list(prefix))
        return out

    def _traverse(self, text: str) -> Trie | None:
        node = self
        for ch in text:
            if ch not in node._children:
                return None
            node = node._children[ch]
        return node


def kmp_search(text: str, pattern: str) -> list[int]:
    """Knuth-Morris-Pratt exact pattern matching in O(n + m)."""
    if not pattern:
        return list(range(len(text) + 1))
    m = len(pattern)
    lps = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[k] != pattern[i]:
            k = lps[k - 1]
        if pattern[k] == pattern[i]:
            k += 1
        lps[i] = k

    matches: list[int] = []
    q = 0
    for i, ch in enumerate(text):
        while q > 0 and pattern[q] != ch:
            q = lps[q - 1]
        if pattern[q] == ch:
            q += 1
        if q == m:
            matches.append(i - m + 1)
            q = lps[q - 1]
    return matches


class _Node:
    __slots__ = ("key", "val", "prev", "next")

    def __init__(self, key: int, val: int) -> None:
        self.key = key
        self.val = val
        self.prev: _Node | None = None
        self.next: _Node | None = None


class LRUCache:
    """O(1) Least Recently Used Cache (hand-written doubly-linked list + dict)."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._map: dict[int, _Node] = {}
        self._head = _Node(0, 0)
        self._tail = _Node(0, 0)
        self._head.next = self._tail
        self._tail.prev = self._head

    def _remove(self, node: _Node) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def get(self, key: int) -> int:
        node = self._map.get(key)
        if node is None:
            return -1
        self._remove(node)
        self._push_front(node)
        return node.val

    def put(self, key: int, val: int) -> None:
        if key in self._map:
            node = self._map[key]
            node.val = val
            self._remove(node)
            self._push_front(node)
            return
        if len(self._map) == self.capacity:
            lru = self._tail.prev
            assert lru is not None and lru is not self._head
            self._remove(lru)
            del self._map[lru.key]
        node = _Node(key, val)
        self._map[key] = node
        self._push_front(node)
