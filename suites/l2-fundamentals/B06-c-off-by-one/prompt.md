Fix the off-by-one memory access bugs in `src/buf.c`:
1. `copy_capped(char *dst, size_t dst_cap, const char *src)` must copy at most `dst_cap - 1` bytes from `src` and always NUL-terminate `dst` (when `dst_cap > 0`), never writing past `dst[dst_cap - 1]`. Returns the number of characters written (excluding NUL).
2. `find_sorted(const int *arr, size_t n, int target)` must perform binary search on `arr[0..n]` without reading `arr[n]` or underflowing `size_t` when `n == 0` or `target < arr[0]`. Returns the matching index or `-1`.
Verify with `make test`.
