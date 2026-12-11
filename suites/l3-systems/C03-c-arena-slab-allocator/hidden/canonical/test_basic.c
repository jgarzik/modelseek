#include "slab.h"
#include <assert.h>
#include <string.h>

int main(void) {
    static unsigned char arena[65536];
    slab_pool_t pool;
    assert(slab_init(&pool, arena, sizeof(arena)) == 0);
    void *p = slab_alloc(&pool, 128, 16);
    assert(p != NULL);
    assert(((uintptr_t)p % 16) == 0);
    memset(p, 0x5A, 128);
    slab_free(&pool, p);
    slab_stats_t st;
    slab_stats(&pool, &st);
    assert(st.live_allocs == 0);
    assert(st.live_bytes == 0);
    return 0;
}
