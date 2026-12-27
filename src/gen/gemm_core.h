#ifndef GEMM_CORE_H
#define GEMM_CORE_H

/*
 * Int8 "NT" dot-product core shared by the optimized FULLY_CONNECTED, BATCH_MATMUL and CONV_2D
 * kernels: acc[r][c] = sum_i x_r[i] * w_c[i] for up to two rows x and n weight rows w (both
 * contiguous along i). Zero points are handled by the callers (folded bias or row/column sums).
 *
 * B1 (default): scalar RV64IMC, 2 rows x 4 channels register blocking.
 * X1 (GEMM_XQMAC8): xqmac8 (8-lane dot product, one add per instruction to accumulate); requires
 * k % 8 == 0 and 8-byte aligned rows.
 */

#include <stdint.h>

#ifdef GEMM_LDPI
#include "../kernels/ldpi.h"
#endif

#ifdef GEMM_XQMAC8
/* xqmac8 rd, rs1, rs2: rd = dot product of eight int8 lanes (rd is write-only); callers add it
 * to their running sum. */
static inline int64_t xqmac8(uint64_t a, uint64_t b)
{
    int64_t d;
    __asm__(".insn r 0x0b, 0, 0x2b, %0, %1, %2" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
#endif

/* acc0[c] (and acc1[c] if x1 != 0) for c in [0, n); w rows are ldw bytes apart. */
static void gemm_nt_rows(const int8_t *x0, const int8_t *x1, const int8_t *w, int32_t ldw,
                         int32_t n, int32_t k, int32_t *acc0, int32_t *acc1)
{
    int32_t c = 0;
#ifdef GEMM_XQMAC8
    const int32_t kw = k / 8;
    const uint64_t *a0 = (const uint64_t *)x0;
    const uint64_t *a1 = (const uint64_t *)(x1 ? x1 : x0);
    for (; c + 4 <= n; c += 4) {
        const uint64_t *w0 = (const uint64_t *)(w + (int64_t)c * ldw);
        const uint64_t *w1 = (const uint64_t *)((const int8_t *)w0 + ldw);
        const uint64_t *w2 = (const uint64_t *)((const int8_t *)w1 + ldw);
        const uint64_t *w3 = (const uint64_t *)((const int8_t *)w2 + ldw);
        int64_t s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
#ifdef GEMM_LDPI
        /* ldpi pre-increments: start each stream pointer one word early; every ldpi then advances its
         * own pointer and loads the next word (no address add, no shared index). */
#define WORD_BEFORE(p) ((const uint64_t *)((uintptr_t)(p) - 8))
        const uint64_t *pa0 = WORD_BEFORE(a0), *pa1 = WORD_BEFORE(a1), *pw0 = WORD_BEFORE(w0),
                       *pw1 = WORD_BEFORE(w1), *pw2 = WORD_BEFORE(w2), *pw3 = WORD_BEFORE(w3);
#endif
        for (int32_t i = 0; i < kw; i++) {
#ifdef GEMM_LDPI
            uint64_t v0 = ldpi8(&pa0), v1 = ldpi8(&pa1);
            uint64_t u0 = ldpi8(&pw0), u1 = ldpi8(&pw1), u2 = ldpi8(&pw2), u3 = ldpi8(&pw3);
#else
            uint64_t v0 = a0[i], v1 = a1[i];
            uint64_t u0 = w0[i], u1 = w1[i], u2 = w2[i], u3 = w3[i];
#endif
            s00 += xqmac8(v0, u0); s01 += xqmac8(v0, u1);
            s02 += xqmac8(v0, u2); s03 += xqmac8(v0, u3);
            s10 += xqmac8(v1, u0); s11 += xqmac8(v1, u1);
            s12 += xqmac8(v1, u2); s13 += xqmac8(v1, u3);
        }
        acc0[c] = (int32_t)s00; acc0[c + 1] = (int32_t)s01; acc0[c + 2] = (int32_t)s02; acc0[c + 3] = (int32_t)s03;
        if (x1) {
            acc1[c] = (int32_t)s10; acc1[c + 1] = (int32_t)s11; acc1[c + 2] = (int32_t)s12; acc1[c + 3] = (int32_t)s13;
        }
    }
    for (; c < n; c++) {
        const uint64_t *w0 = (const uint64_t *)(w + (int64_t)c * ldw);
        int64_t s0 = 0, s1 = 0;
        for (int32_t i = 0; i < kw; i++) {
            s0 += xqmac8(a0[i], w0[i]);
            s1 += xqmac8(a1[i], w0[i]);
        }
        acc0[c] = (int32_t)s0;
        if (x1) acc1[c] = (int32_t)s1;
    }
#else
    const int8_t *y1 = x1 ? x1 : x0;
    for (; c + 4 <= n; c += 4) {
        const int8_t *w0 = w + (int64_t)c * ldw, *w1 = w0 + ldw, *w2 = w1 + ldw, *w3 = w2 + ldw;
        int32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
        for (int32_t i = 0; i < k; i++) {
            int32_t v0 = x0[i], v1 = y1[i];
            int32_t u0 = w0[i], u1 = w1[i], u2 = w2[i], u3 = w3[i];
            s00 += v0 * u0; s01 += v0 * u1; s02 += v0 * u2; s03 += v0 * u3;
            s10 += v1 * u0; s11 += v1 * u1; s12 += v1 * u2; s13 += v1 * u3;
        }
        acc0[c] = s00; acc0[c + 1] = s01; acc0[c + 2] = s02; acc0[c + 3] = s03;
        if (x1) {
            acc1[c] = s10; acc1[c + 1] = s11; acc1[c + 2] = s12; acc1[c + 3] = s13;
        }
    }
    for (; c < n; c++) {
        const int8_t *w0 = w + (int64_t)c * ldw;
        int32_t s0 = 0, s1 = 0;
        for (int32_t i = 0; i < k; i++) {
            s0 += (int32_t)x0[i] * w0[i];
            s1 += (int32_t)y1[i] * w0[i];
        }
        acc0[c] = s0;
        if (x1) acc1[c] = s1;
    }
#endif
}

#ifdef GEMM_XACC
/*
 * X7 (docs/EXT_XACC.md): sixteen 32-bit accumulators inside the xqmac unit.
 *   xqmacc a, rs1, rs2: acc[a] += dot product of eight int8 lanes (no register is written)
 *   xqmrd  rd, a:       rd = acc[a]; acc[a] = 0
 * The accumulators are not general registers, so a 4-row x 4-channel tile fits: 8 ldpi + 16 xqmacc per
 * 128 MACs (the 2 x 4 xqmac8 loop needs 6 loads + 8 xqmac8 + 8 adds per 64 MACs).
 */
#define XQMACC(a, x, y) __asm__ volatile(".insn r 0x0b, 2, 0x2b, x" #a ", %0, %1" : : "r"(x), "r"(y))
#define XQMRD(a) ({ int64_t v_; __asm__ volatile(".insn r 0x0b, 3, 0x2b, %0, x" #a ", x0" : "=r"(v_)); (int32_t)v_; })
#define XACC_WORD_BEFORE(p) ((const uint64_t *)((uintptr_t)(p) - 8))

/*
 * X10 dual-issue: contiguous norvc blocks (GCC must not insert compressed spills between
 * ldpi and xqmacc). Split into two 4-pair asms to stay under GCC's 30-operand limit.
 * Pair eligibility still depends on instruction alignment and the following word.
 * Mid-k: 8× (ldpi next ∥ xqmacc old) + 8 leftover xqmacc; last k: 16 solo xqmacc.
 */
#ifdef GEMM_DUAL
/* Align before disabling RVC so the assembler can insert a 16-bit pad.
 * Keep this experiment opt-in to preserve the original -O and -O2 controls. */
#ifdef GEMM_DUAL_ALIGN
#define X10_ALIGN ".balign 4\n"
#else
#define X10_ALIGN ""
#endif
/* 4 pairs: load n0..n3 via p0..p3 while MAC row `a0..a3` with (vx, u0..u3). 13 operands. */
#define X10_PAIR4(a0, a1, a2, a3, n0, n1, n2, n3, p0, p1, p2, p3, vx, u0, u1, u2, u3) \
    __asm__ volatile(                                                         \
        ".option push\n" X10_ALIGN ".option norvc\n"                           \
        ".insn i 0x2b, 3, %0, 8(%4)\n"                                        \
        ".insn r 0x0b, 2, 0x2b, x" #a0 ", %8, %9\n"                           \
        ".insn i 0x2b, 3, %1, 8(%5)\n"                                        \
        ".insn r 0x0b, 2, 0x2b, x" #a1 ", %8, %10\n"                          \
        ".insn i 0x2b, 3, %2, 8(%6)\n"                                        \
        ".insn r 0x0b, 2, 0x2b, x" #a2 ", %8, %11\n"                          \
        ".insn i 0x2b, 3, %3, 8(%7)\n"                                        \
        ".insn r 0x0b, 2, 0x2b, x" #a3 ", %8, %12\n"                          \
        ".option pop\n"                                                       \
        : "=&r"(n0), "=&r"(n1), "=&r"(n2), "=&r"(n3),                          \
          "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3)                               \
        : "r"(vx), "r"(u0), "r"(u1), "r"(u2), "r"(u3)                          \
        : "memory")
#endif

/* acc[r][c] = x_r . w_c for r < 4, c < n (n % 4 == 0, k % 8 == 0, 8-byte aligned rows ldw bytes apart) */
static void gemm_nt_4rows(const int8_t *const x[4], const int8_t *w, int32_t ldw, int32_t n, int32_t k,
                          int32_t *const acc[4])
{
    const int32_t kw = k / 8;
    for (int32_t c = 0; c < n; c += 4) {
        const int8_t *w0 = w + (int64_t)c * ldw;
        const uint64_t *pa0 = XACC_WORD_BEFORE(x[0]), *pa1 = XACC_WORD_BEFORE(x[1]),
                       *pa2 = XACC_WORD_BEFORE(x[2]), *pa3 = XACC_WORD_BEFORE(x[3]),
                       *pw0 = XACC_WORD_BEFORE(w0), *pw1 = XACC_WORD_BEFORE(w0 + ldw),
                       *pw2 = XACC_WORD_BEFORE(w0 + 2 * ldw), *pw3 = XACC_WORD_BEFORE(w0 + 3 * ldw);
#ifdef GEMM_DUAL
        /* Software-pipeline across k: prime 8 loads, then each later k issues
         * two blocks of four load/MAC pairs + eight solo MACs, then rotate. */
        uint64_t v0 = ldpi8(&pa0), v1 = ldpi8(&pa1), v2 = ldpi8(&pa2), v3 = ldpi8(&pa3);
        uint64_t u0 = ldpi8(&pw0), u1 = ldpi8(&pw1), u2 = ldpi8(&pw2), u3 = ldpi8(&pw3);
        for (int32_t i = 0; i < kw; i++) {
            if (i + 1 < kw) {
                uint64_t nv0, nv1, nv2, nv3, nu0, nu1, nu2, nu3;
                /* macs 0-3 with v0 while loading next x rows; macs 4-7 with v1 while loading w */
                X10_PAIR4(0, 1, 2, 3, nv0, nv1, nv2, nv3, pa0, pa1, pa2, pa3, v0, u0, u1, u2, u3);
                X10_PAIR4(4, 5, 6, 7, nu0, nu1, nu2, nu3, pw0, pw1, pw2, pw3, v1, u0, u1, u2, u3);
                XQMACC(8, v2, u0); XQMACC(9, v2, u1); XQMACC(10, v2, u2); XQMACC(11, v2, u3);
                XQMACC(12, v3, u0); XQMACC(13, v3, u1); XQMACC(14, v3, u2); XQMACC(15, v3, u3);
                v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
                u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
            } else {
                XQMACC(0, v0, u0); XQMACC(1, v0, u1); XQMACC(2, v0, u2); XQMACC(3, v0, u3);
                XQMACC(4, v1, u0); XQMACC(5, v1, u1); XQMACC(6, v1, u2); XQMACC(7, v1, u3);
                XQMACC(8, v2, u0); XQMACC(9, v2, u1); XQMACC(10, v2, u2); XQMACC(11, v2, u3);
                XQMACC(12, v3, u0); XQMACC(13, v3, u1); XQMACC(14, v3, u2); XQMACC(15, v3, u3);
            }
        }
#else
        for (int32_t i = 0; i < kw; i++) {
            uint64_t v0 = ldpi8(&pa0), v1 = ldpi8(&pa1), v2 = ldpi8(&pa2), v3 = ldpi8(&pa3);
            uint64_t u0 = ldpi8(&pw0), u1 = ldpi8(&pw1), u2 = ldpi8(&pw2), u3 = ldpi8(&pw3);
            XQMACC(0, v0, u0); XQMACC(1, v0, u1); XQMACC(2, v0, u2); XQMACC(3, v0, u3);
            XQMACC(4, v1, u0); XQMACC(5, v1, u1); XQMACC(6, v1, u2); XQMACC(7, v1, u3);
            XQMACC(8, v2, u0); XQMACC(9, v2, u1); XQMACC(10, v2, u2); XQMACC(11, v2, u3);
            XQMACC(12, v3, u0); XQMACC(13, v3, u1); XQMACC(14, v3, u2); XQMACC(15, v3, u3);
        }
#endif
        int32_t *a0 = acc[0] + c, *a1 = acc[1] + c, *a2 = acc[2] + c, *a3 = acc[3] + c;
        a0[0] = XQMRD(0); a0[1] = XQMRD(1); a0[2] = XQMRD(2); a0[3] = XQMRD(3);
        a1[0] = XQMRD(4); a1[1] = XQMRD(5); a1[2] = XQMRD(6); a1[3] = XQMRD(7);
        a2[0] = XQMRD(8); a2[1] = XQMRD(9); a2[2] = XQMRD(10); a2[3] = XQMRD(11);
        a3[0] = XQMRD(12); a3[1] = XQMRD(13); a3[2] = XQMRD(14); a3[3] = XQMRD(15);
    }
}
#endif

#endif
