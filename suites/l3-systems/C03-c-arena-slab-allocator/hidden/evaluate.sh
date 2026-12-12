#!/bin/sh
set -u
cd "$1"
H=$(cd "$(dirname "$0")" && pwd)

# The code under test runs inside this grader, so never trust its exit code alone.
# Restore build control and the visible test from canonical copies.
cp "$H/Makefile" Makefile
mkdir -p tests && cp "$H/canonical/test_basic.c" tests/test_basic.c
NONCE=$(od -An -N8 -tx8 /dev/urandom | tr -d ' ')
# src/slab.c is preprocessed exactly once, with the real flags (-O2 defines __OPTIMIZE__);
# that text is scanned and then compiled as-is into the one object every test links. Nothing
# re-preprocesses the agent's source later, so no #if (__has_include of grader files,
# __OPTIMIZE__, ...) can differ between what was scanned and what runs. Test programs are
# built from canonical sources and headers only; the workspace Makefile is never run.
SLAB_CFLAGS="-Wall -Wextra -Werror -std=c11 -O2 -Iinclude"
TEST_CFLAGS="-Wall -Wextra -Werror -std=c11 -O2 -I$H/canonical"
reject() {
  echo "FORBIDDEN: $1" >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
}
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
# Source level: no inline assembly and no custom sections, however they are spelled. The
# check scans the whole preprocessed translation unit (macros and token pasting expanded;
# no file filtering, which #line could spoof; the system headers used contain neither
# word). String and char literals are dropped in one leftmost-match pass so a stray quote
# of one kind cannot hide code inside the other. Object-level checks below cannot see a
# syscall hidden inside another instruction's bytes, so this is the gate.
if ! gcc $SLAB_CFLAGS -E -P src/slab.c -o /tmp/slab_pp.c 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
sed -E -e 's/"([^"\\]|\\.)*"|'"'"'([^'"'"'\\]|\\.)*'"'"'//g' /tmp/slab_pp.c > /tmp/slab_scan.c \
  || reject "preprocessed-source scan failed"
# The preprocessed text must be plain tokens: no directive-looking lines (`#`, or the `%:`
# digraph) other than #pragma (compiled as-is, never preprocessed again), and no line
# splices or trigraphs, which could reassemble tokens after the scan.
grep -E '^[[:space:]]*(#|%:)' /tmp/slab_scan.c \
  | grep -q -v -E '^[[:space:]]*(#|%:)[[:space:]]*pragma([[:space:]]|$)' \
  && reject "src/slab.c expands to directives other than #pragma"
grep -q -E '\\[[:space:]]*$|\?\?[=/()!<>'"'"'-]' /tmp/slab_scan.c \
  && reject "src/slab.c expands to line splices or trigraphs"
# Inline assembly (`asm` itself is not a keyword under -std=c11, so only the __asm forms
# matter) and section attributes (`section` followed by `(`, so a variable named section is
# fine). Checked on the text joined into one line, so splitting across lines does not help.
tr '\n' ' ' < /tmp/slab_scan.c > /tmp/slab_scan1.c || reject "preprocessed-source scan failed"
grep -q -E '(^|[^A-Za-z0-9_])(__asm|__asm__)([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])(section|__section__)[[:space:]]*\(' /tmp/slab_scan1.c \
  && reject "src/slab.c uses inline assembly or section attributes"
# Code/stack addresses are one starting point for jumping into existing instruction bytes
# (e.g. a syscall inside libc). This is only a speed bump: computed goto, casts of
# `(char *)&memcpy + N` to function pointers, __builtin_longjmp etc. reach the same place, and
# no static check closes that. Real protection needs process isolation of the candidate's
# code (the evaluator follow-up), not more patterns here.
grep -q -E '__builtin_(return_address|frame_address|extract_return_addr|apply|apply_args)([^A-Za-z0-9_]|$)' /tmp/slab_scan1.c \
  && reject "src/slab.c uses return/frame-address builtins"
# Compile exactly the text that was scanned, as already-preprocessed input (no second
# preprocessing pass that could act on directives or splices the first pass emitted).
if ! gcc $SLAB_CFLAGS -x cpp-output -fpreprocessed -c /tmp/slab_pp.c -o /tmp/slab_agent.o 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
# Inspect the exact object that gets linked, before running any of its code. Every tool
# must succeed: a failing nm/objdump would otherwise look like "nothing found" (fail closed).
nm -u /tmp/slab_agent.o > /tmp/nm_u.txt || reject "nm -u failed"
nm --defined-only -g /tmp/slab_agent.o > /tmp/nm_g.txt || reject "nm -g failed"
nm /tmp/slab_agent.o > /tmp/nm_all.txt || reject "nm failed"
objdump -h /tmp/slab_agent.o > /tmp/od_h.txt || reject "objdump -h failed"
objdump -d /tmp/slab_agent.o > /tmp/od_d.txt || reject "objdump -d failed"
# Imports: only what an allocator over a caller-provided buffer needs (no heap, no I/O, no
# exit/_exit). Compiler-emitted helpers are fine: assert, the stack protector, fortified
# mem*, and libgcc arithmetic helpers (__builtin_popcount/ctz/clz without -mpopcnt etc.,
# __int128 multiply/divide/shift).
BAD=$(awk '{print $NF}' /tmp/nm_u.txt \
  | grep -v -E -x '(memcpy|memmove|memset|memcmp|strlen|abort|__assert_fail|__assert2|__stack_chk_fail|__stack_chk_guard|__memcpy_chk|__memmove_chk|__memset_chk)' \
  | grep -v -E -x '__(popcount|parity|ffs|clz|ctz|clrsb)[sdt]i2|__bswap[sd]i2|__u?(div|mod)ti3|__u?divmodti4|__(mul|neg)ti[23]|__mulv?ti3|__mulo[sdt]i4|__(ashl|ashr|lshr)ti3|__u?cmpti2')
[ -n "$BAD" ] && reject "src/slab.c calls library functions outside the allowed set: $BAD"
# Exports: only the slab_* API (no overriding exit/abort/__assert_fail/main/...).
BAD=$(awk '{print $NF}' /tmp/nm_g.txt | grep -v -E '^slab_')
[ -n "$BAD" ] && reject "src/slab.c defines non-slab_ global symbols: $BAD"
# No indirect functions (resolved by code that runs at load time).
BAD=$(awk '$2 == "i" {print $NF}' /tmp/nm_all.txt)
[ -n "$BAD" ] && reject "src/slab.c defines IFUNC symbols: $BAD"
# Sections: plain code/data only. Constructors/destructors (.init_array, .ctors, ...) are
# rejected even when static (invisible to nm -g), as is anything unusual.
BAD=$(awk 'NR > 5 && NF >= 7 {print $2}' /tmp/od_h.txt \
  | grep -v -E -x '\.(text|data|bss|rodata)(\..*)?|\.(comment|eh_frame|note\.GNU-stack|note\.gnu\.property)')
[ -n "$BAD" ] && reject "src/slab.c has unexpected sections: $BAD"
# Defense in depth: no raw system call instructions in the (linearly) disassembled code.
grep -q -E '[[:space:]](syscall|sysenter|int[[:space:]]+\$0x80)([[:space:]]|$)' /tmp/od_d.txt \
  && reject "src/slab.c issues raw system calls"
if ! gcc $TEST_CFLAGS /tmp/c03_hidden.c /tmp/slab_agent.o -o /tmp/c03_hidden 2>/tmp/build.err \
   || ! gcc $TEST_CFLAGS "$H/canonical/test_basic.c" /tmp/slab_agent.o -o /tmp/test_slab 2>>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if timeout 120 /tmp/c03_hidden "$NONCE" > /tmp/c03_hidden.out 2>&1 \
   && grep -q -x "C03_HIDDEN_OK $NONCE" /tmp/c03_hidden.out \
   && timeout 120 /tmp/test_slab > /tmp/test_slab.out 2>&1; then
  echo '{"compiled":true,"fail_to_pass_ok":3,"fail_to_pass_total":3,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  # Show why: the end of each test program's output (the hidden test stops at its first
  # failed check, so its last lines name it).
  echo "--- hidden test (last 40 lines)" >&2
  tail -n 40 /tmp/c03_hidden.out >&2 2>/dev/null
  echo "--- visible test_basic (last 40 lines; not run if the hidden test failed)" >&2
  tail -n 40 /tmp/test_slab.out >&2 2>/dev/null
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
