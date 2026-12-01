CC ?= cc
CFLAGS := -std=c11 -O3 -Wall -Wextra -Werror

.PHONY: test clean

test_c_algos: csrc/test_c_algos.c
	$(CC) $(CFLAGS) -o test_c_algos csrc/test_c_algos.c

test: test_c_algos
	./test_c_algos

clean:
	rm -f test_c_algos
