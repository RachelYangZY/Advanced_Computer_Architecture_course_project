// stage9_xacc.c -- self-checking test for the X7 accumulator file (xqmacc / xqmrd) in RTL and on Spike.
//   xqmacc a, rs1, rs2: acc[a] += 8-lane int8 dot product (no register write)
//   xqmrd  rd, a:       rd = sext(acc[a]); acc[a] = 0
// Expected output on a correct core: all fail counts 0, then PASS.
//
//   1. random: 16 accumulators x 64 xqmacc each (interleaved), read back, read again (cleared -> 0)
//   2. wrap-around: large sums wrap modulo 2^32 and xqmrd sign-extends bit 31
//   3. xqmrd right after xqmacc to the same accumulator (distance 1, 2, 3), and its result used at once
//   4. no false register dependency: xqmacc acc5 leaves x5 alone; an x5 producer right before xqmacc acc5
//   5. squashed xqmacc: in the shadow of a taken branch (not accumulated)
//   6. 4-row x 4-channel GEMM kernel (gemm_nt_4rows, with ldpi) vs C reference
//   7. timing: 200 back-to-back xqmacc; one 4x4 GEMM inner-loop iteration

#include <stdio.h>
#include <stdint.h>
#include "../kernels/xqmac8.c"
#include "../kernels/ldpi.h"
#define GEMM_XQMAC8
#define GEMM_LDPI
#define GEMM_XACC
#define GEMM_DUAL
#include "../gen/gemm_core.h"

#define R10(x) x x x x x x x x x x
#define R200(x) R10(R10(x)) R10(R10(x))

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }

static uint64_t seed = 0x0badc0ffee123457ull;
static uint64_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }

static int32_t dot8(uint64_t a, uint64_t b) { return (int32_t)xqmac8_reference(a, b); }

#define N1 64
static uint64_t va[16][N1], vb[16][N1];

#define K6 192
#define NC6 16
static int8_t x6[4][K6] __attribute__((aligned(8)));
static int8_t w6[NC6][K6] __attribute__((aligned(8)));
static int32_t acc6[4][NC6];

int main(void)
{
    int rand_fail = 0, clear_fail = 0, wrap_fail = 0, near_fail = 0, false_fail = 0, squash_fail = 0, gemm_fail = 0;

    // 1. random, all 16 accumulators interleaved
    for (int a = 0; a < 16; a++)
        for (int i = 0; i < N1; i++) { va[a][i] = rnd(); vb[a][i] = rnd(); }
    for (int i = 0; i < N1; i++) {
        XQMACC(0, va[0][i], vb[0][i]);   XQMACC(1, va[1][i], vb[1][i]);   XQMACC(2, va[2][i], vb[2][i]);
        XQMACC(3, va[3][i], vb[3][i]);   XQMACC(4, va[4][i], vb[4][i]);   XQMACC(5, va[5][i], vb[5][i]);
        XQMACC(6, va[6][i], vb[6][i]);   XQMACC(7, va[7][i], vb[7][i]);   XQMACC(8, va[8][i], vb[8][i]);
        XQMACC(9, va[9][i], vb[9][i]);   XQMACC(10, va[10][i], vb[10][i]); XQMACC(11, va[11][i], vb[11][i]);
        XQMACC(12, va[12][i], vb[12][i]); XQMACC(13, va[13][i], vb[13][i]); XQMACC(14, va[14][i], vb[14][i]);
        XQMACC(15, va[15][i], vb[15][i]);
    }
    int32_t got[16] = {XQMRD(0), XQMRD(1), XQMRD(2), XQMRD(3), XQMRD(4), XQMRD(5), XQMRD(6), XQMRD(7),
                       XQMRD(8), XQMRD(9), XQMRD(10), XQMRD(11), XQMRD(12), XQMRD(13), XQMRD(14), XQMRD(15)};
    int32_t again[16] = {XQMRD(0), XQMRD(1), XQMRD(2), XQMRD(3), XQMRD(4), XQMRD(5), XQMRD(6), XQMRD(7),
                         XQMRD(8), XQMRD(9), XQMRD(10), XQMRD(11), XQMRD(12), XQMRD(13), XQMRD(14), XQMRD(15)};
    for (int a = 0; a < 16; a++) {
        int32_t exp = 0;
        for (int i = 0; i < N1; i++) exp += dot8(va[a][i], vb[a][i]);
        if (got[a] != exp) rand_fail++;
        if (again[a] != 0) clear_fail++;
    }

    // 2. wrap-around: 0x7f7f.. . 0x7f7f.. = 8 * 16129 = 129032 per xqmacc; 16700 of them pass 2^31
    {
        uint64_t p = 0x7f7f7f7f7f7f7f7full;
        uint32_t exp = 0;
        for (int i = 0; i < 16700; i++) { XQMACC(3, p, p); exp += 129032u; }
        int64_t v;
        __asm__ volatile(".insn r 0x0b, 3, 0x2b, %0, x3, x0" : "=r"(v));
        if (v != (int64_t)(int32_t)exp) wrap_fail++;
    }

    // 3. xqmrd at distance 1, 2, 3 after the last xqmacc, result used by the next instruction
    for (int t = 0; t < 100; t++) {
        uint64_t a1 = rnd(), b1 = rnd(), a2 = rnd(), b2 = rnd();
        int64_t r1, r2, r3, s1;
        int64_t exp = (int64_t)(dot8(a1, b1) + dot8(a2, b2));
        __asm__ volatile(".insn r 0x0b, 2, 0x2b, x7, %2, %3\n .insn r 0x0b, 2, 0x2b, x7, %4, %5\n"
                         ".insn r 0x0b, 3, 0x2b, %0, x7, x0\n addi %1, %0, 1\n"
                         : "=&r"(r1), "=&r"(s1) : "r"(a1), "r"(b1), "r"(a2), "r"(b2));
        __asm__ volatile(".insn r 0x0b, 2, 0x2b, x7, %1, %2\n .insn r 0x0b, 2, 0x2b, x7, %3, %4\n nop\n"
                         ".insn r 0x0b, 3, 0x2b, %0, x7, x0\n"
                         : "=&r"(r2) : "r"(a1), "r"(b1), "r"(a2), "r"(b2));
        __asm__ volatile(".insn r 0x0b, 2, 0x2b, x7, %1, %2\n .insn r 0x0b, 2, 0x2b, x7, %3, %4\n nop\n nop\n"
                         ".insn r 0x0b, 3, 0x2b, %0, x7, x0\n"
                         : "=&r"(r3) : "r"(a1), "r"(b1), "r"(a2), "r"(b2));
        if (r1 != exp || s1 != exp + 1 || r2 != exp || r3 != exp) near_fail++;
    }

    // 4. register x5 vs accumulator 5: xqmacc acc5 must not write x5 or wait on it
    for (int t = 0; t < 100; t++) {
        uint64_t a1 = rnd(), b1 = rnd(), k = rnd();
        uint64_t x5out;
        int64_t r;
        __asm__ volatile("mv t0, %2\n .insn r 0x0b, 2, 0x2b, x5, %3, %4\n mv %0, t0\n .insn r 0x0b, 3, 0x2b, %1, x5, x0\n"
                         : "=&r"(x5out), "=&r"(r) : "r"(k), "r"(a1), "r"(b1) : "t0");
        if (x5out != k || r != (int64_t)dot8(a1, b1)) false_fail++;
    }

    // 5. an xqmacc behind a taken branch is fetched and squashed: acc9 must stay 0
    for (int t = 0; t < 50; t++) {
        uint64_t a1 = rnd() | 0x0101010101010101ull;
        int64_t r;
        __asm__ volatile("beq x0, x0, 1f\n .insn r 0x0b, 2, 0x2b, x9, %1, %1\n .insn r 0x0b, 2, 0x2b, x9, %1, %1\n"
                         "1: .insn r 0x0b, 3, 0x2b, %0, x9, x0\n" : "=&r"(r) : "r"(a1));
        if (r != 0) squash_fail++;
    }

    // 6. 4 x 4-channel-group GEMM kernel vs C reference
    for (int r = 0; r < 4; r++) for (int i = 0; i < K6; i++) x6[r][i] = (int8_t)rnd();
    for (int c = 0; c < NC6; c++) for (int i = 0; i < K6; i++) w6[c][i] = (int8_t)rnd();
    {
        const int8_t *xr[4] = {x6[0], x6[1], x6[2], x6[3]};
        int32_t *ar[4] = {acc6[0], acc6[1], acc6[2], acc6[3]};
        gemm_nt_4rows(xr, &w6[0][0], K6, NC6, K6, ar);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < NC6; c++) {
                int32_t exp = 0;
                for (int i = 0; i < K6; i++) exp += x6[r][i] * w6[c][i];
                if (acc6[r][c] != exp) gemm_fail++;
            }
    }

    // 7. timing; the second pass runs with warm caches
    uint64_t t0, t1, t2, t3;
    for (int pass = 0; pass < 2; pass++) {
        uint64_t p = rnd(), q = rnd();
        t0 = rd_cycle();
        R200(__asm__ volatile(".insn r 0x0b, 2, 0x2b, x1, %0, %1" : : "r"(p), "r"(q));)
        t1 = rd_cycle();
        (void)XQMRD(1);
        const int8_t *xr[4] = {x6[0], x6[1], x6[2], x6[3]};
        int32_t *ar[4] = {acc6[0], acc6[1], acc6[2], acc6[3]};
        t2 = rd_cycle();
        gemm_nt_4rows(xr, &w6[0][0], K6, NC6, K6, ar);   // 4 channel groups x 24 iterations
        t3 = rd_cycle();
    }

    printf("rand_fail=%d clear_fail=%d wrap_fail=%d near_fail=%d false_fail=%d squash_fail=%d gemm_fail=%d\n",
           rand_fail, clear_fail, wrap_fail, near_fail, false_fail, squash_fail, gemm_fail);
    printf("warm cycles: 200 xqmacc %d; gemm_nt_4rows 4x16x192 (96 inner iterations) %d\n", (int)(t1 - t0), (int)(t3 - t2));
    int fails = rand_fail + clear_fail + wrap_fail + near_fail + false_fail + squash_fail + gemm_fail;
    printf(fails ? "FAIL\n" : "PASS\n");
    return fails;
}
