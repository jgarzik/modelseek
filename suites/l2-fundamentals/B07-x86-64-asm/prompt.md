Implement the x86-64 System V AMD64 assembly function `asm_dot_u32` in `src/dot.S` (GAS AT&T or Intel syntax):
C prototype:
`uint64_t asm_dot_u32(const uint32_t *a, const uint32_t *b, size_t n);`
It must compute the 64-bit unsigned dot product `sum_{i=0}^{n-1} ((uint64_t)a[i] * (uint64_t)b[i])` without 32-bit multiplication truncation, handle `n == 0` (returning `0`), preserve all callee-saved registers, and avoid executable stack warnings (`.section .note.GNU-stack,"",@progbits`). Verify with `make test`.
