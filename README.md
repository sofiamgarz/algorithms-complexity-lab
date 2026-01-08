# Algorithms, Data Structures & Empirical Complexity Lab

Clean, interview-grade implementations of fundamental algorithms and data structures in **Python** and **C11**, paired with randomized differential test suites (comparing optimized implementations against brute-force / stdlib references) and empirical runtime scaling checks.

## Implemented Modules

| Category | Implementations | Time Complexity |
| :--- | :--- | :---: |
| **Dynamic Programming** (`dp.py`) | 0/1 Knapsack (with reconstruction), Patience-Sort LIS, Levenshtein Edit Distance, Matrix Chain Order | $O(nW)$, $O(n\log n)$, $O(nm)$, $O(n^3)$ |
| **Graphs** (`graphs.py`) | Dijkstra, A*, Bellman-Ford (cycle detection), Kruskal MST + Union-Find, Tarjan SCC, Kahn Topo Sort, Dinic Max-Flow | $O((V+E)\log V)$, $O(VE)$, $O(V+E)$, $O(V^2 E)$ |
| **Data Structures** (`structures.py`) | Lazy-Propagation Segment Tree, Fenwick Tree (BIT), Trie, KMP String Matching, Hand-written $O(1)$ LRU Cache | $O(\log n)$, $O(n+m)$, $O(1)$ |
| **C11 Core** (`csrc/test_c_algos.c`) | Intrusive doubly-linked list + open-bucket hash table $O(1)$ LRU Cache (`-O3 -Wall -Wextra -Werror`) | $O(1)$ |

## Measured Benchmarks

| Benchmark | Measured Result |
| :--- | :---: |
| **C11 LRU Cache (1,000,000 ops)** | **25.92M ops/sec** (`38.59 ms`) |
| **Python LRU Cache (200,000 ops)** | **5.68M ops/sec** (C11 is **4.6x faster**) |
| **LIS ($n = 32{,}000$)** | `5.48 ms` (empirical log-log exponent `1.02`) |
| **KMP ($n = 160{,}000$)** | Empirical exponent `0.94` (linear $O(n+m)$) |
| **Dijkstra ($V = 8{,}000, E = 32{,}000$)** | `7.19 ms` (empirical exponent `1.17`) |
| **Lazy Segment Tree (20k range ops, $N=100{,}000$)** | `227.68 ms` |

## Run & Verify

```bash
make test
pytest -v
PYTHONPATH=src python benchmarks/verify_complexity.py
```
