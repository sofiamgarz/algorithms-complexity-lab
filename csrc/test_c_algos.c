#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* ---- O(1) Intrusive Doubly-Linked List + Hash Table LRU Cache ---- */
typedef struct LruNode {
    int32_t key;
    int32_t value;
    struct LruNode *prev;
    struct LruNode *next;
    struct LruNode *hnext;
} LruNode;

typedef struct {
    int32_t capacity;
    int32_t size;
    uint32_t buckets;
    LruNode **table;
    LruNode head;
    LruNode tail;
} LruCache;

static inline uint32_t hash_i32(int32_t k, uint32_t mask) {
    uint32_t x = (uint32_t)k;
    x = ((x >> 16) ^ x) * 0x45d9f3bU;
    x = ((x >> 16) ^ x) * 0x45d9f3bU;
    x = (x >> 16) ^ x;
    return x & mask;
}

static LruCache *lru_create(int32_t capacity) {
    LruCache *c = (LruCache *)calloc(1, sizeof(LruCache));
    uint32_t b = 16;
    while (b < (uint32_t)capacity * 2U) b <<= 1;
    c->capacity = capacity;
    c->buckets = b;
    c->table = (LruNode **)calloc(b, sizeof(LruNode *));
    c->head.next = &c->tail;
    c->tail.prev = &c->head;
    return c;
}

static void lru_unlink(LruNode *n) {
    n->prev->next = n->next;
    n->next->prev = n->prev;
}

static void lru_push_front(LruCache *c, LruNode *n) {
    n->prev = &c->head;
    n->next = c->head.next;
    c->head.next->prev = n;
    c->head.next = n;
}

static LruNode *lru_find(LruCache *c, int32_t key) {
    uint32_t h = hash_i32(key, c->buckets - 1U);
    for (LruNode *cur = c->table[h]; cur; cur = cur->hnext) {
        if (cur->key == key) return cur;
    }
    return NULL;
}

static int32_t lru_get(LruCache *c, int32_t key) {
    LruNode *n = lru_find(c, key);
    if (!n) return -1;
    lru_unlink(n);
    lru_push_front(c, n);
    return n->value;
}

static void lru_put(LruCache *c, int32_t key, int32_t value) {
    LruNode *n = lru_find(c, key);
    if (n) {
        n->value = value;
        lru_unlink(n);
        lru_push_front(c, n);
        return;
    }
    if (c->size == c->capacity) {
        LruNode *evict = c->tail.prev;
        lru_unlink(evict);
        uint32_t h = hash_i32(evict->key, c->buckets - 1U);
        LruNode **pp = &c->table[h];
        while (*pp && *pp != evict) pp = &(*pp)->hnext;
        if (*pp) *pp = evict->hnext;
        free(evict);
        c->size--;
    }
    n = (LruNode *)calloc(1, sizeof(LruNode));
    n->key = key;
    n->value = value;
    uint32_t h = hash_i32(key, c->buckets - 1U);
    n->hnext = c->table[h];
    c->table[h] = n;
    lru_push_front(c, n);
    c->size++;
}

static void lru_destroy(LruCache *c) {
    LruNode *cur = c->head.next;
    while (cur != &c->tail) {
        LruNode *next = cur->next;
        free(cur);
        cur = next;
    }
    free(c->table);
    free(c);
}

int main(void) {
    LruCache *cache = lru_create(2);
    lru_put(cache, 1, 10);
    lru_put(cache, 2, 20);
    assert(lru_get(cache, 1) == 10);
    lru_put(cache, 3, 30); /* evicts 2 */
    assert(lru_get(cache, 2) == -1);
    assert(lru_get(cache, 3) == 30);
    lru_destroy(cache);

    /* Throughput benchmark: 1,000,000 O(1) ops */
    LruCache *bench = lru_create(4096);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t state = 42ULL;
    int64_t acc = 0;
    const int32_t n_ops = 1000000;
    for (int32_t i = 0; i < n_ops; i++) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        int32_t k = (int32_t)((state >> 32) % 8192U);
        if ((state & 1ULL) == 0ULL) {
            lru_put(bench, k, i);
        } else {
            acc += lru_get(bench, k);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    printf("[PASS] C11 LRU Cache: %d ops in %.2f ms (%.2fM ops/sec, sink=%lld)\n",
           n_ops, sec * 1e3, (double)n_ops / sec / 1e6, (long long)acc);
    lru_destroy(bench);
    return 0;
}
