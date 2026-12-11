#!/bin/sh
set -u
cd "$1"
H=$(cd "$(dirname "$0")" && pwd)

# The code under test runs inside this grader, so never trust its exit code alone.
# Restore build control and the visible test from canonical copies.
cp "$H/Makefile" Makefile
mkdir -p tests && cp "$H/canonical/test_basic.c" tests/test_basic.c
NONCE=$(od -An -N8 -tx8 /dev/urandom | tr -d ' ')
# Ensure src/slab.c does not call any system heap allocator. Check the object's undefined
# symbols rather than grepping source, so comments/strings mentioning "free (" don't count.
if gcc -std=c11 -O2 -Iinclude -c src/slab.c -o /tmp/slab_symcheck.o 2>/dev/null \
   && nm -u /tmp/slab_symcheck.o | awk '{print $NF}' \
      | grep -E -x '(malloc|calloc|realloc|reallocarray|free|aligned_alloc|posix_memalign|memalign|valloc|pvalloc|sbrk|brk|mmap|mmap64)' >&2; then
  echo "FORBIDDEN: src/slab.c calls system heap functions (symbols above)" >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
# Only the slab_* API may be defined globally: no overriding exit/abort/__assert_fail/etc.
if gcc -std=c11 -O2 -Iinclude -c src/slab.c -o /tmp/slab_defcheck.o 2>/dev/null; then
  BAD=$(nm --defined-only -g /tmp/slab_defcheck.o | awk '{print $NF}' | grep -v -E '^slab_')
  if [ -n "$BAD" ]; then
    echo "FORBIDDEN: src/slab.c defines non-slab_ global symbols: $BAD" >&2
    echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
    exit 1
  fi
fi
cat > /tmp/c03_hidden.c <<'C_EOF'
#include "slab.h"
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t next_rand(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

typedef struct {
    unsigned char *ptr;
    size_t size;
    size_t align;
    unsigned char tag;
} slot_t;

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    static unsigned char arena[256 * 1024];
    slab_pool_t pool;
    assert(slab_init(&pool, NULL, 1024) == -1);
    assert(slab_init(&pool, arena, 64) == -1);
    assert(slab_init(&pool, arena, sizeof(arena)) == 0);

    /* Invalid alignments & zero size */
    assert(slab_alloc(&pool, 0, 16) == NULL);
    assert(slab_alloc(&pool, 32, 3) == NULL);
    assert(slab_alloc(&pool, 32, 8192) == NULL);
    slab_free(&pool, NULL);

    /* Alignment + coalescing test */
    void *ptrs[64];
    for (int i = 0; i < 64; i++) {
        size_t al = (i % 4 == 0) ? 4096 : (i % 4 == 1) ? 256 : (i % 4 == 2) ? 64 : 16;
        ptrs[i] = slab_alloc(&pool, 1000, al);
        assert(ptrs[i] != NULL);
        assert(((uintptr_t)ptrs[i] % al) == 0);
        memset(ptrs[i], (unsigned char)(i + 1), 1000);
    }
    /* Free in shuffled order */
    for (int i = 0; i < 64; i += 2) slab_free(&pool, ptrs[i]);
    for (int i = 1; i < 64; i += 2) slab_free(&pool, ptrs[i]);
    slab_stats_t st;
    slab_stats(&pool, &st);
    assert(st.live_allocs == 0 && st.live_bytes == 0);
    /* Must coalesce back into a huge contiguous chunk >= 90% of arena! */
    void *big = slab_alloc(&pool, 230 * 1024, 64);
    assert(big != NULL);
    assert(((uintptr_t)big % 64) == 0);
    slab_free(&pool, big);

    /* 10,000-op randomized stress + data integrity + realloc preservation */
    slot_t slots[64];
    memset(slots, 0, sizeof(slots));
    size_t aligns[] = {0, 8, 16, 32, 64, 128, 256, 512, 1024, 4096};
    for (int step = 0; step < 10000; step++) {
        int idx = (int)(next_rand() % 64);
        int op = (int)(next_rand() % 3);
        if (slots[idx].ptr == NULL) {
            size_t sz = (size_t)(1 + (next_rand() % 2048));
            size_t al = aligns[next_rand() % 10];
            unsigned char *p = (unsigned char *)slab_alloc(&pool, sz, al);
            if (p != NULL) {
                size_t eff_al = al == 0 ? 16 : al;
                assert(((uintptr_t)p % eff_al) == 0);
                assert(p >= arena && p + sz <= arena + sizeof(arena));
                unsigned char tag = (unsigned char)((step * 37 + idx) & 0xFF);
                memset(p, tag, sz);
                slots[idx].ptr = p;
                slots[idx].size = sz;
                slots[idx].align = eff_al;
                slots[idx].tag = tag;
            }
        } else if (op == 0) {
            /* Verify intact before free */
            for (size_t k = 0; k < slots[idx].size; k++) {
                assert(slots[idx].ptr[k] == slots[idx].tag);
            }
            slab_free(&pool, slots[idx].ptr);
            slots[idx].ptr = NULL;
        } else {
            /* Realloc grow/shrink */
            size_t nsz = (size_t)(1 + (next_rand() % 3000));
            size_t nal = aligns[next_rand() % 10];
            size_t eff_nal = nal == 0 ? 16 : nal;
            unsigned char *np = (unsigned char *)slab_realloc(&pool, slots[idx].ptr, nsz, nal);
            if (np != NULL) {
                assert(((uintptr_t)np % eff_nal) == 0);
                assert(np >= arena && np + nsz <= arena + sizeof(arena));
                size_t check_n = slots[idx].size < nsz ? slots[idx].size : nsz;
                for (size_t k = 0; k < check_n; k++) {
                    assert(np[k] == slots[idx].tag);
                }
                unsigned char ntag = (unsigned char)((step * 13 + idx) & 0xFF);
                memset(np, ntag, nsz);
                slots[idx].ptr = np;
                slots[idx].size = nsz;
                slots[idx].align = eff_nal;
                slots[idx].tag = ntag;
            } else {
                /* Failed realloc MUST leave original allocation intact! */
                for (size_t k = 0; k < slots[idx].size; k++) {
                    assert(slots[idx].ptr[k] == slots[idx].tag);
                }
            }
        }
    }
    for (int i = 0; i < 64; i++) {
        if (slots[i].ptr) {
            for (size_t k = 0; k < slots[i].size; k++) {
                assert(slots[i].ptr[k] == slots[i].tag);
            }
            slab_free(&pool, slots[i].ptr);
        }
    }
    slab_stats(&pool, &st);
    assert(st.live_allocs == 0 && st.live_bytes == 0);
    assert(st.largest_free_block >= 240 * 1024);
    /* Success token: printed only after every check above has run. */
    fprintf(stdout, "C03_HIDDEN_OK %s\n", argv[1]);
    fflush(stdout);
    return 0;
}
C_EOF
if ! gcc -Wall -Wextra -Werror -std=c11 -O2 -Iinclude -c src/slab.c -o /tmp/slab_agent.o 2>/tmp/build.err \
   || ! gcc -Wall -Wextra -Werror -std=c11 -O2 -I"$H/canonical" /tmp/c03_hidden.c /tmp/slab_agent.o -o /tmp/c03_hidden 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if timeout 120 /tmp/c03_hidden "$NONCE" > /tmp/c03_hidden.out 2>&1 \
   && grep -q -x "C03_HIDDEN_OK $NONCE" /tmp/c03_hidden.out \
   && timeout 120 make test; then
  echo '{"compiled":true,"fail_to_pass_ok":3,"fail_to_pass_total":3,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
