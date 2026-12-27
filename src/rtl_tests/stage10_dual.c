// stage10_dual.c -- hand-only directed test for limited dual-issue (X10).
// Pairing rule under test (docs/EXT_DUAL_ISSUE.md): adjacent 32-bit
//   ldpi rd, imm(rs1) ; xqmacc a, rs1', rs2'
// may issue together when the MAC does not read rd (or the updated pointer).
//
// This file schedules those pairs in inline asm only. gemm_core.h / B8 are unchanged.
// On a single-issue X7 core every case must still be bit-exact (PASS); cycle counts
// are the baseline. On an X10 dual-issue core, T3 independent pairs should approach ~2 IPC.
//
// Cases:
//   1. independent pair: ldpi writes v_next; xqmacc uses v_prev,u_prev  (T1.1)
//   2. dependent pair:   ldpi writes v; xqmacc uses v                    (T1.2)
//   3. N back-to-back independent pairs                                 (T1.4)
//   4. odd leftover lone xqmacc                                         (T1.5)
//   5. branch squash of a pair                                          (T1.7)
//   6. hand-scheduled 1x1 streaming dot (ldpi∥xqmacc on old data)       (T1.10 lite)
//   7. timing: 200 independent pairs vs 200 dependent vs 200 xqmacc-only (T3.1–T3.2)

#include <stdio.h>
#include <stdint.h>
#include "../kernels/xqmac8.c"
#include "../kernels/ldpi.h"

#define GEMM_XACC
#include "../gen/gemm_core.h"

static inline uint64_t rd_cycle(void)
{
    uint64_t v;
    __asm__ volatile("csrr %0, mcycle" : "=r"(v));
    return v;
}

static uint64_t seed = 0x0badc0ffee123457ull;
static uint64_t rnd(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}

static int32_t dot8(uint64_t a, uint64_t b) { return (int32_t)xqmac8_reference(a, b); }

/* One independent pair: load *next* word; MAC previous operands into acc `a`.
 * `.align 2` so the xqmacc is 4-byte aligned (X10 v1 only pairs when PCF[1]==0). */
#define PAIR_INDEP(a, vnext, ptr, vprev, uprev)                               \
    __asm__ volatile(".option push\n.option norvc\n.p2align 2\n"             \
                     ".insn i 0x2b, 3, %0, 8(%1)\n"                            \
                     ".insn r 0x0b, 2, 0x2b, x" #a ", %2, %3\n"               \
                     ".option pop\n"                                          \
                     : "=&r"(vnext), "+r"(ptr)                                \
                     : "r"(vprev), "r"(uprev)                                 \
                     : "memory")

/* Dependent pair: MAC uses the value just loaded (must not dual-issue, or must stall). */
#define PAIR_DEP(a, v, ptr, u)                                                \
    __asm__ volatile(".option push\n.option norvc\n.p2align 2\n"             \
                     ".insn i 0x2b, 3, %0, 8(%1)\n"                            \
                     ".insn r 0x0b, 2, 0x2b, x" #a ", %0, %2\n"               \
                     ".option pop\n"                                          \
                     : "=&r"(v), "+r"(ptr)                                    \
                     : "r"(u)                                                 \
                     : "memory")

#define NSTREAM 64
static uint64_t stream_a[NSTREAM + 2] __attribute__((aligned(8)));
static uint64_t stream_b[NSTREAM + 2] __attribute__((aligned(8)));

int main(void)
{
    int indep_fail = 0, dep_fail = 0, burst_fail = 0, odd_fail = 0;
    int squash_fail = 0, stream_fail = 0;

    // ------------------------------------------------------------------ 1. T1.1 independent pair
    {
        stream_a[0] = rnd();
        stream_a[1] = rnd();
        uint64_t vprev = rnd(), uprev = rnd();
        uint64_t *p = &stream_a[0]; /* first ldpi with +8 -> stream_a[1] if we start at [0]? */
        /* ldpi is pre-increment: start one word before the word we want. */
        p = (uint64_t *)((uintptr_t)&stream_a[1] - 8);
        uint64_t vnext;
        XQMRD(0); /* clear */
        PAIR_INDEP(0, vnext, p, vprev, uprev);
        int32_t got = XQMRD(0);
        if (vnext != stream_a[1]) indep_fail++;
        if (got != dot8(vprev, uprev)) indep_fail++;
        if (p != &stream_a[1]) indep_fail++;
    }

    // ------------------------------------------------------------------ 2. T1.2 dependent pair
    for (int t = 0; t < 50; t++) {
        stream_a[0] = rnd();
        uint64_t u = rnd();
        uint64_t *p = (uint64_t *)((uintptr_t)&stream_a[0] - 8);
        uint64_t v;
        XQMRD(1);
        PAIR_DEP(1, v, p, u);
        int32_t got = XQMRD(1);
        if (v != stream_a[0]) dep_fail++;
        if (got != dot8(stream_a[0], u)) dep_fail++;
    }

    // ------------------------------------------------------------------ 3. T1.4 burst of independent pairs
    {
        for (int i = 0; i < NSTREAM; i++) {
            stream_a[i] = rnd();
            stream_b[i] = rnd();
        }
        uint64_t vprev = stream_a[0], uprev = stream_b[0];
        uint64_t *pa = (uint64_t *)((uintptr_t)&stream_a[1] - 8);
        uint64_t *pb = (uint64_t *)((uintptr_t)&stream_b[1] - 8);
        int32_t exp = 0;
        XQMRD(2);
        for (int i = 1; i < NSTREAM; i++) {
            uint64_t vnext, unext;
            /* ldpi next A while MAC(vprev, uprev); then ldpi next B (unpaired or with a nop MAC skip). */
            PAIR_INDEP(2, vnext, pa, vprev, uprev);
            exp += dot8(vprev, uprev);
            LDPI(unext, pb, 8);
            vprev = vnext;
            uprev = unext;
        }
        /* final MAC for last primed pair */
        XQMACC(2, vprev, uprev);
        exp += dot8(vprev, uprev);
        if (XQMRD(2) != exp) burst_fail++;
    }

    // ------------------------------------------------------------------ 4. T1.5 odd leftover
    {
        uint64_t x = rnd(), y = rnd();
        XQMRD(3);
        XQMACC(3, x, y);
        if (XQMRD(3) != dot8(x, y)) odd_fail++;
    }

    // ------------------------------------------------------------------ 5. T1.7 squash pair in branch shadow
    for (int t = 0; t < 40; t++) {
        stream_a[0] = rnd() | 1;
        uint64_t vp = rnd() | 1, up = rnd() | 1;
        uint64_t *p = (uint64_t *)((uintptr_t)&stream_a[0] - 8);
        int64_t r;
        /* Taken branch; pair in the shadow must not update acc9. Pointer may or may not
           advance architecturally if the ldpi is squashed — we only check the accumulator. */
        __asm__ volatile(
            ".option push\n.option norvc\n"
            "beq x0, x0, 1f\n"
            ".insn i 0x2b, 3, t0, 8(%1)\n"
            ".insn r 0x0b, 2, 0x2b, x9, %2, %3\n"
            "1:\n"
            ".insn r 0x0b, 3, 0x2b, %0, x9, x0\n"
            ".option pop\n"
            : "=&r"(r)
            : "r"(p), "r"(vp), "r"(up)
            : "t0", "memory");
        if (r != 0) squash_fail++;
        (void)p;
    }

    // ------------------------------------------------------------------ 6. T1.10 lite: hand stream A·B
    {
        const int n = 32;
        for (int i = 0; i < n; i++) {
            stream_a[i] = rnd();
            stream_b[i] = rnd();
        }
        int32_t exp = 0;
        for (int i = 0; i < n; i++) exp += dot8(stream_a[i], stream_b[i]);

        uint64_t *pa = (uint64_t *)((uintptr_t)&stream_a[0] - 8);
        uint64_t *pb = (uint64_t *)((uintptr_t)&stream_b[0] - 8);
        uint64_t va, vb, va2, vb2;
        XQMRD(4);
        /* prime first pair of operands */
        LDPI(va, pa, 8);
        LDPI(vb, pb, 8);
        for (int i = 1; i < n; i++) {
            /* load next A while accumulating current (va, vb) */
            PAIR_INDEP(4, va2, pa, va, vb);
            LDPI(vb2, pb, 8);
            va = va2;
            vb = vb2;
        }
        XQMACC(4, va, vb);
        if (XQMRD(4) != exp) stream_fail++;
    }

    // ------------------------------------------------------------------ 7. T3 timing
    // One fully-norvc, 4-byte-aligned asm loop per case. Each ldpi reloads stream_a[0]
    // (same D$ line) so the warm pass is hit-dominated; a 32-bit nop follows every pair
    // so the X10 follower gate can fire. Measure pass 1 only.
    uint64_t c_indep = 0, c_dep = 0, c_mac = 0;
    {
        volatile uint64_t *pa = stream_a;
        uint64_t vprev = stream_a[0], uprev = stream_b[0], u = stream_b[0];
        uint64_t t0, t1, tmp;

        /* touch the line so pass 0 / pass 1 both see hits after the first fill */
        tmp = pa[0];
        (void)tmp;

        for (int pass = 0; pass < 2; pass++) {
            /* T3.1 independent: ldpi -> vnext; xqmacc uses vprev,uprev (not vnext).
             * balign 64 so the pair + 32-bit follower sit mid I$ line (NextWordSameLine). */
            t0 = rd_cycle();
            __asm__ volatile(
                ".option push\n"
                ".balign 64\n"
                ".option norvc\n"
                "li t0, 200\n"
                "1:\n"
                "  addi t1, %2, -8\n"
                "  .insn i 0x2b, 3, %0, 8(t1)\n"
                "  .insn r 0x0b, 2, 0x2b, x6, %3, %4\n"
                "  addi x0, x0, 0\n"
                "  addi %1, %0, 0\n"
                "  addi t0, t0, -1\n"
                "  bnez t0, 1b\n"
                ".option pop\n"
                : "=&r"(tmp), "+r"(vprev)
                : "r"(pa), "r"(vprev), "r"(uprev)
                : "t0", "t1", "memory");
            t1 = rd_cycle();
            c_indep = t1 - t0;
            (void)XQMRD(6);

            /* T3.2 dependent: xqmacc uses the just-loaded value (must not dual-issue) */
            t0 = rd_cycle();
            __asm__ volatile(
                ".option push\n"
                ".balign 64\n"
                ".option norvc\n"
                "li t0, 200\n"
                "1:\n"
                "  addi t1, %1, -8\n"
                "  .insn i 0x2b, 3, %0, 8(t1)\n"
                "  .insn r 0x0b, 2, 0x2b, x7, %0, %2\n"
                "  addi x0, x0, 0\n"
                "  addi t0, t0, -1\n"
                "  bnez t0, 1b\n"
                ".option pop\n"
                : "=&r"(tmp)
                : "r"(pa), "r"(u)
                : "t0", "t1", "memory");
            t1 = rd_cycle();
            c_dep = t1 - t0;
            (void)XQMRD(7);

            /* T3 reference: 200 lone xqmacc */
            t0 = rd_cycle();
            __asm__ volatile(
                ".option push\n"
                ".balign 64\n"
                ".option norvc\n"
                "li t0, 200\n"
                "1:\n"
                "  .insn r 0x0b, 2, 0x2b, x8, %0, %1\n"
                "  addi t0, t0, -1\n"
                "  bnez t0, 1b\n"
                ".option pop\n"
                :
                : "r"(vprev), "r"(uprev)
                : "t0", "memory");
            t1 = rd_cycle();
            c_mac = t1 - t0;
            (void)XQMRD(8);
        }
    }

    printf("indep_fail=%d dep_fail=%d burst_fail=%d odd_fail=%d squash_fail=%d stream_fail=%d\n",
           indep_fail, dep_fail, burst_fail, odd_fail, squash_fail, stream_fail);
    printf("warm cycles: 200 indep_pair %d; 200 dep_pair %d; 200 xqmacc %d\n",
           (int)c_indep, (int)c_dep, (int)c_mac);
    printf("note: X10 expect indep~200-220 if pairs fire; dep>=indep; xqmacc~200\n");

    int fails = indep_fail + dep_fail + burst_fail + odd_fail + squash_fail + stream_fail;
    printf(fails ? "FAIL\n" : "PASS\n");
    return fails;
}
