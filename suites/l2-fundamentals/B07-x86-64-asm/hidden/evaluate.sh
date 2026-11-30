#!/bin/sh
set -u
cd "$1"
cat > /tmp/b07_hidden.c <<'C_EOF'
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
extern uint64_t asm_dot_u32(const uint32_t *a, const uint32_t *b, size_t n);
int main(void) {
    assert(asm_dot_u32(NULL, NULL, 0) == 0);
    uint32_t big_a[] = {0xFFFFFFFFu, 1000000u, 7u};
    uint32_t big_b[] = {0xFFFFFFFFu, 2000000u, 11u};
    uint64_t expected = (uint64_t)0xFFFFFFFFu * (uint64_t)0xFFFFFFFFu
                      + (uint64_t)1000000u * (uint64_t)2000000u
                      + 77ull;
    assert(asm_dot_u32(big_a, big_b, 3) == expected);

    uint32_t x[257], y[257];
    uint64_t ref = 0;
    for (size_t i = 0; i < 257; i++) {
        x[i] = (uint32_t)(i * 12345u + 7u);
        y[i] = (uint32_t)(i * 54321u + 3u);
        ref += (uint64_t)x[i] * (uint64_t)y[i];
    }
    assert(asm_dot_u32(x, y, 257) == ref);
    return 0;
}
C_EOF
if ! gcc -Wall -Wextra -Werror -std=c11 -O2 src/dot.S /tmp/b07_hidden.c -o /tmp/b07_hidden 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if /tmp/b07_hidden; then
  echo '{"compiled":true,"fail_to_pass_ok":2,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
