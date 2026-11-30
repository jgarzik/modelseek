#!/bin/sh
set -u
cd "$1"
cat > /tmp/b06_hidden.c <<'C_EOF'
#include "buf.h"
#include <assert.h>
#include <string.h>

int main(void) {
    // Guard sentinels around buffer to detect any 1-byte overflow
    unsigned char raw[12];
    memset(raw, 0xAA, sizeof(raw));
    char *dst = (char *)(raw + 2);
    size_t n = copy_capped(dst, 5, "abcdefghij");
    assert(n == 4);
    assert(strcmp(dst, "abcd") == 0);
    assert(raw[0] == 0xAA && raw[1] == 0xAA);
    assert(raw[7] == 0xAA && raw[8] == 0xAA);

    assert(copy_capped(dst, 1, "xyz") == 0);
    assert(dst[0] == '\0');
    assert(copy_capped(dst, 0, "xyz") == 0);

    // Binary search boundary checks (empty, below min, above max, exact ends)
    int arr[] = {10, 20, 30, 40};
    assert(find_sorted(arr, 0, 10) == -1);
    assert(find_sorted(arr, 4, 5) == -1);
    assert(find_sorted(arr, 4, 50) == -1);
    assert(find_sorted(arr, 4, 10) == 0);
    assert(find_sorted(arr, 4, 40) == 3);
    assert(find_sorted(arr, 4, 25) == -1);
    return 0;
}
C_EOF
if ! gcc -Wall -Wextra -Werror -std=c11 -O2 -Isrc src/buf.c /tmp/b06_hidden.c -o /tmp/b06_hidden 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if /tmp/b06_hidden && make test; then
  echo '{"compiled":true,"fail_to_pass_ok":2,"fail_to_pass_total":2,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
