#include <assert.h>
#include <stddef.h>
#include <stdint.h>
extern uint64_t asm_dot_u32(const uint32_t *a, const uint32_t *b, size_t n);
int main(void) {
    uint32_t a[] = {2, 3, 4};
    uint32_t b[] = {5, 6, 7};
    assert(asm_dot_u32(a, b, 3) == 56);
    return 0;
}
