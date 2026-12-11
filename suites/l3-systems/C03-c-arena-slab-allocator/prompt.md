Implement a general-purpose fixed-buffer memory allocator in `src/slab.c` (and `include/slab.h` if needed, preserving the public function prototypes and struct definition).

### Constraints & Specification
- **NO `malloc`, `calloc`, `realloc`, or `free`** may be called anywhere in `src/slab.c`! All allocator state and metadata must live inside the caller-provided buffer `[buf, buf + buf_size)`.
- `src/slab.c` may call only these library functions: `memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `abort` and `assert`. Compiler builtins such as `__builtin_popcountll` and `__int128` arithmetic are fine. It must not use inline assembly (`asm`/`__asm__`), `section` attributes, `__builtin_return_address`/`__builtin_frame_address`, constructors or destructors (`__attribute__((constructor))`/`destructor`) or IFUNCs, and the only global symbols it may define are the `slab_*` API. The grader rejects anything else.
- Must compile cleanly with `gcc -Wall -Wextra -Werror -std=c11 -O2`.
- Functions in `include/slab.h`:
  - `int slab_init(slab_pool_t *pool, void *buf, size_t buf_size);`
    - Initializes the pool over `[buf, buf + buf_size)`. Return `0` on success, `-1` if `pool == NULL`, `buf == NULL`, or `buf_size < 128`.
  - `void *slab_alloc(slab_pool_t *pool, size_t size, size_t align);`
    - Allocates at least `size` usable bytes aligned to `align`.
    - If `align == 0`, treat as `alignof(max_align_t)` (16). Reject non-power-of-two alignments or `align > 4096` by returning `NULL`.
    - If `size == 0`, return `NULL`.
    - Returned pointer `p` MUST satisfy `(uintptr_t)p % align == 0` and `[p, p + size)` MUST lie strictly inside `[buf, buf + buf_size)` with no overlap with any other live allocation or allocator metadata.
  - `void slab_free(slab_pool_t *pool, void *ptr);`
    - `slab_free(pool, NULL)` is a safe no-op.
    - Must immediately **coalesce** adjacent free blocks (both previous and next neighbors!) so freeing fragmented blocks restores contiguous space.
  - `void *slab_realloc(slab_pool_t *pool, void *ptr, size_t new_size, size_t align);`
    - If `ptr == NULL`, behaves like `slab_alloc(pool, new_size, align)`.
    - If `new_size == 0`, frees `ptr` and returns `NULL`.
    - Must preserve `min(old_size, new_size)` bytes of data. If allocation of the new size fails, `ptr` MUST remain valid and untouched and `slab_realloc` returns `NULL`.
    - Should expand in-place when adjacent free space permits (and shrink/split when appropriate), or allocate-copy-free otherwise, always honoring `align`.
  - `void slab_stats(const slab_pool_t *pool, slab_stats_t *out);`
    - Fills `live_allocs` (exact count of currently live allocations), `live_bytes` (sum of usable bytes of live allocations), and `largest_free_block` (largest contiguous free payload currently allocatable).
- **Space efficiency**: metadata and alignment padding must be reclaimed on free. Whenever no allocations are live, `largest_free_block` must be at least `buf_size - 16384` bytes, regardless of the preceding allocation/free/realloc history, and a single `slab_alloc` of that many bytes (with `align <= 64`) must succeed.

Verify with `make test`.
