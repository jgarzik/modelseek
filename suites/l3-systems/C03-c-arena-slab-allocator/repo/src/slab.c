#include "slab.h"
#include <string.h>

int slab_init(slab_pool_t *pool, void *buf, size_t buf_size) {
    if (!pool || !buf || buf_size < 128) return -1;
    pool->base = buf;
    pool->size = buf_size;
    pool->head = buf;
    pool->live_allocs = 0;
    pool->live_bytes = 0;
    return 0;
}

void *slab_alloc(slab_pool_t *pool, size_t size, size_t align) {
    (void)pool; (void)size; (void)align;
    return NULL;
}

void slab_free(slab_pool_t *pool, void *ptr) {
    (void)pool; (void)ptr;
}

void *slab_realloc(slab_pool_t *pool, void *ptr, size_t new_size, size_t align) {
    (void)pool; (void)ptr; (void)new_size; (void)align;
    return NULL;
}

void slab_stats(const slab_pool_t *pool, slab_stats_t *out) {
    if (!pool || !out) return;
    out->live_allocs = pool->live_allocs;
    out->live_bytes = pool->live_bytes;
    out->largest_free_block = 0;
}
