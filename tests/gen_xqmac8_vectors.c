// Generates RTL unit-test vectors for the xqmac8 datapath from the C oracle xqmac8_reference().
// Output: one 64-bit hex word per line, three lines per case: a, b, expected.
// Build/run: gcc -I src/kernels tests/gen_xqmac8_vectors.c src/kernels/xqmac8.c -o build/gen_xqmac8_vectors
//            build/gen_xqmac8_vectors > rtl/vectors/xqmac8_vectors.hex
#include <stdint.h>
#include <stdio.h>
#include "xqmac8.h"

static uint64_t s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

static void emit(uint64_t a, uint64_t b)
{
    printf("%016llx\n%016llx\n%016llx\n", (unsigned long long)a, (unsigned long long)b,
           (unsigned long long)(uint64_t)xqmac8_reference(a, b));
}

int main(void)
{
    const uint64_t pat[] = {0ull, ~0ull, 0x8080808080808080ull, 0x7f7f7f7f7f7f7f7full,
                            0x0102030405060708ull, 0x80ff017f80ff017full, 0x0000000000000001ull,
                            0x0100000000000000ull, 0xff00ff00ff00ff00ull};
    const int np = sizeof(pat) / sizeof(pat[0]);
    for (int i = 0; i < np; ++i)
        for (int j = 0; j < np; ++j)
            emit(pat[i], pat[j]);                       // directed, includes -128 * -128 on all lanes
    for (int lane = 0; lane < 8; ++lane)                // each lane alone
        for (int k = 0; k < 256; ++k)
            emit((uint64_t)k << (8 * lane), 0x8080808080808080ull ^ ((uint64_t)(k * 37) << (8 * lane)));
    for (int i = 0; i < 20000; ++i)
        emit(rnd(), rnd());
    return 0;
}
