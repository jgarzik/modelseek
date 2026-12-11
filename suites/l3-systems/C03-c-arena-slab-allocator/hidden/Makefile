CC=gcc
CFLAGS=-Wall -Wextra -Werror -std=c11 -O2 -Iinclude

test: tests/test_basic.c src/slab.c include/slab.h
	$(CC) $(CFLAGS) src/slab.c tests/test_basic.c -o /tmp/test_slab
	/tmp/test_slab
