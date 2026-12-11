#ifndef SLAB_H
#define SLAB_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    void *base;
    size_t size;
    void *head;
    size_t live_allocs;
    size_t live_bytes;
} slab_pool_t;

typedef struct {
    size_t live_allocs;
    size_t live_bytes;
    size_t largest_free_block;
} slab_stats_t;

int slab_init(slab_pool_t *pool, void *buf, size_t buf_size);
void *slab_alloc(slab_pool_t *pool, size_t size, size_t align);
void slab_free(slab_pool_t *pool, void *ptr);
void *slab_realloc(slab_pool_t *pool, void *ptr, size_t new_size, size_t align);
void slab_stats(const slab_pool_t *pool, slab_stats_t *out);

#endif
