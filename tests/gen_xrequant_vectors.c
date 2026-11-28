// Generates RTL unit-test vectors for the xrequant datapath from the C oracle xrequant_reference().
// Output: one 64-bit hex word per line, three lines per case: rs1 (sign-extended accumulator),
// rs2 (packed operand), expected rd (sign-extended int8).
// Build/run: gcc -I src/kernels tests/gen_xrequant_vectors.c -o build/gen_xrequant_vectors
//            build/gen_xrequant_vectors > rtl/vectors/xrequant_vectors.hex
#include <stdint.h>
#include <stdio.h>
#include "xrequant_encoding.h"
#include "xrequant_ref.h"

static uint64_t s = 0x2545F4914F6CDD1Dull;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }

static void emit(int32_t acc, uint64_t rs2)
{
    printf("%016llx\n%016llx\n%016llx\n", (unsigned long long)(uint64_t)(int64_t)acc,
           (unsigned long long)rs2, (unsigned long long)(uint64_t)(int64_t)xrequant_reference(acc, rs2));
}

int main(void)
{
    static const int32_t edge[] = {0, 1, -1, 2, -2, 127, -128, 255, 32767, -32768, 1 << 30, -(1 << 30),
                                   INT32_MAX, INT32_MAX - 1, INT32_MIN, INT32_MIN + 1, 0x40000000, 0x7fff0000};
    static const int shifts[] = {0, -1, -2, -7, -8, -15, -16, -30, -31, 1, 2, 5, 15, 31, -32, -100, -128, 32, 100, 127};
    const int ne = sizeof(edge) / sizeof(edge[0]), ns = sizeof(shifts) / sizeof(shifts[0]);
    // directed: edge accumulators x edge multipliers x shifts x modes (incl. INT32_MIN * INT32_MIN)
    for (int a = 0; a < ne; ++a)
        for (int m = 0; m < ne; ++m)
            for (int k = 0; k < ns; ++k)
                for (int mode = 0; mode < 4; ++mode)
                    emit(edge[a], xrequant_pack(edge[m], shifts[k], (int)(int8_t)(a * 31 + k), mode));
    // random: mostly realistic (multiplier in [2^30, 2^31), shift -31..31), some fully random operands
    for (int i = 0; i < 10000; ++i) {
        uint64_t r = rnd();
        int32_t acc = (int32_t)(rnd() >> 8) >> (r & 31);
        int32_t mult = (r >> 8 & 1) ? (int32_t)(0x40000000u | ((uint32_t)rnd() & 0x3fffffffu)) : (int32_t)rnd();
        int sh = (r >> 9 & 7) == 0 ? (int)((r >> 16) % 256) - 128 : (int)((r >> 16) % 63) - 31;
        emit(acc, xrequant_pack(mult, sh, (int)(int8_t)(r >> 24), (int)(r >> 32 & 3)));
    }
    return 0;
}
