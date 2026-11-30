#include "buf.h"
#include <assert.h>
#include <string.h>
int main(void) {
    char out[16];
    assert(copy_capped(out, sizeof(out), "hi") == 2);
    assert(strcmp(out, "hi") == 0);
    int a[] = {1, 3, 5, 7};
    assert(find_sorted(a, 4, 5) == 2);
    return 0;
}
