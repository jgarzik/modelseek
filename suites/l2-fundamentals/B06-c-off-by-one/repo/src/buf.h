#ifndef BUF_H
#define BUF_H
#include <stddef.h>
#include <sys/types.h>
size_t copy_capped(char *dst, size_t dst_cap, const char *src);
ssize_t find_sorted(const int *arr, size_t n, int target);
#endif
