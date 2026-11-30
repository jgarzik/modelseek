#include "buf.h"
#include <string.h>

size_t copy_capped(char *dst, size_t dst_cap, const char *src) {
    if (dst_cap == 0) return 0;
    size_t i = 0;
    while (src[i] != '\0' && i <= dst_cap) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
    return i;
}

ssize_t find_sorted(const int *arr, size_t n, int target) {
    size_t lo = 0, hi = n;
    while (lo <= hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (arr[mid] == target) return (ssize_t)mid;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}
