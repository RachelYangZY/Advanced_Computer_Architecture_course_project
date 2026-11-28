// stage3_xrequant.c -- self-checking test for the xrequant RTL datapath (and for the Spike model).
// Expected output on a correct core:  rand_fail=0 dep_fail=0 mix_fail=0 ... PASS
//
//   1. random operands (all four mode values, shifts beyond +-31, INT32_MIN corners) vs xrequant_reference()
//   2. dependent use at distance 1, 2, 3 (the result of xrequant is needed by the next instructions)
//   3. mixing with mul and xqmac8: mul -> xrequant, xrequant -> mul, xqmac8 -> xrequant, xrequant -> xqmac8,
//      xrequant -> xrequant as source A and as source B
//   4. timing: 200 dependent xrequant, 200 independent, and xrequant + dependent add (cycles per region)

#include <stdio.h>
#include <stdint.h>
#include "../kernels/xrequant_encoding.h"
#include "../kernels/xrequant_ref.h"
#include "../kernels/xqmac8.c"

#define XREQ(rd, a, b) __asm__ volatile(".insn r 0x0b, 1, 0x2b, %0, %1, %2" : "=r"(rd) : "r"(a), "r"(b))
#define XQ_ASM(dst, s1, s2) ".insn r 0x0b, 0, 0x2b, " dst ", " s1 ", " s2 "\n"
#define XR_ASM(dst, s1, s2) ".insn r 0x0b, 1, 0x2b, " dst ", " s1 ", " s2 "\n"

#define R10(x) x x x x x x x x x x
#define R200(x) R10(R10(x)) R10(R10(x))

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }

static uint64_t seed = 0x1234567887654321ull;
static uint64_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }

static uint64_t make_rs2(void)
{
    uint64_t r = rnd();
    int32_t mult = (r & 1) ? (int32_t)(0x40000000u | ((uint32_t)rnd() & 0x3fffffffu)) : (int32_t)rnd();
    int sh = (r >> 1 & 7) == 0 ? (int)((r >> 8) % 256) - 128 : (int)((r >> 8) % 63) - 31;
    return xrequant_pack(mult, sh, (int)(int8_t)(r >> 20), (int)(r >> 28 & 3));
}

int main(void)
{
    int rand_fail = 0, dep_fail = 0, mix_fail = 0;

    // 1. random operands and corner cases (rs1 holds a sign-extended 32-bit accumulator)
    for (int i = 0; i < 3000; i++) {
        int32_t acc = (int32_t)(rnd() >> 8) >> (rnd() & 31);
        uint64_t rs2 = make_rs2();
        if (i == 0) { acc = INT32_MIN; rs2 = xrequant_pack(INT32_MIN, 0, 0, 1); }
        if (i == 1) { acc = INT32_MIN; rs2 = xrequant_pack(INT32_MIN, -5, 3, 2); }
        if (i == 2) { acc = INT32_MAX; rs2 = xrequant_pack(INT32_MAX, 31, 0, 1); }
        uint64_t a = (uint64_t)(int64_t)acc, r;
        XREQ(r, a, rs2);
        if (r != (uint64_t)(int64_t)xrequant_reference(acc, rs2)) rand_fail++;
    }

    // 2. dependent add at distance 1, 2, 3
    for (int i = 0; i < 500; i++) {
        int32_t acc = (int32_t)(rnd() >> 8) >> (rnd() & 31);
        uint64_t a = (uint64_t)(int64_t)acc, rs2 = make_rs2(), c = rnd();
        uint64_t x, y1, y2, y3;
        uint64_t exp = (uint64_t)(int64_t)xrequant_reference(acc, rs2) + c;
        __asm__ volatile(XR_ASM("%0", "%2", "%3") "add %1, %0, %4\n"
                         : "=&r"(x), "=&r"(y1) : "r"(a), "r"(rs2), "r"(c));
        __asm__ volatile(XR_ASM("%0", "%2", "%3") "nop\n add %1, %0, %4\n"
                         : "=&r"(x), "=&r"(y2) : "r"(a), "r"(rs2), "r"(c));
        __asm__ volatile(XR_ASM("%0", "%2", "%3") "nop\n nop\n add %1, %0, %4\n"
                         : "=&r"(x), "=&r"(y3) : "r"(a), "r"(rs2), "r"(c));
        if (y1 != exp || y2 != exp || y3 != exp) dep_fail++;
    }

    // 3. mixing with mul, xqmac8 and itself
    for (int i = 0; i < 500; i++) {
        uint64_t p = rnd(), q = rnd(), rs2 = make_rs2();
        // mul -> xrequant: accumulator comes from a multiply
        uint64_t m1 = p * (q & 0xffff), r1;
        int32_t acc1 = (int32_t)m1;
        __asm__ volatile("mul %0, %2, %3\n" XR_ASM("%1", "%0", "%4")
                         : "=&r"(m1), "=&r"(r1) : "r"(p), "r"(q & 0xffff), "r"(rs2));
        if (r1 != (uint64_t)(int64_t)xrequant_reference(acc1, rs2)) mix_fail++;

        // xrequant -> mul: the multiply uses the xrequant result
        int32_t acc2 = (int32_t)(rnd() >> 8) >> (rnd() & 31);
        uint64_t a2 = (uint64_t)(int64_t)acc2, r2, m2;
        uint64_t e2 = (uint64_t)(int64_t)xrequant_reference(acc2, rs2) * q;
        __asm__ volatile(XR_ASM("%0", "%2", "%3") "mul %1, %0, %4\n"
                         : "=&r"(r2), "=&r"(m2) : "r"(a2), "r"(rs2), "r"(q));
        if (m2 != e2) mix_fail++;

        // xqmac8 -> xrequant: the dot product is the accumulator (forwarded from M)
        uint64_t x3, r3;
        int32_t acc3 = (int32_t)xqmac8_reference(p, q);
        __asm__ volatile(XQ_ASM("%0", "%2", "%3") XR_ASM("%1", "%0", "%4")
                         : "=&r"(x3), "=&r"(r3) : "r"(p), "r"(q), "r"(rs2));
        if (r3 != (uint64_t)(int64_t)xrequant_reference(acc3, rs2)) mix_fail++;

        // xrequant -> xqmac8: the requantized value is an operand of the dot product
        uint64_t r4, d4;
        uint64_t e4 = (uint64_t)xqmac8_reference((uint64_t)(int64_t)xrequant_reference(acc2, rs2), q);
        __asm__ volatile(XR_ASM("%0", "%2", "%3") XQ_ASM("%1", "%0", "%4")
                         : "=&r"(r4), "=&r"(d4) : "r"(a2), "r"(rs2), "r"(q));
        if (d4 != e4) mix_fail++;

        // xrequant -> xrequant: result as accumulator (source A) and as packed operand (source B)
        uint64_t s5, t5, u5;
        int8_t v1 = xrequant_reference(acc2, rs2);
        int8_t v2 = xrequant_reference((int32_t)v1, rs2);
        uint64_t e5 = (uint64_t)(int64_t)xrequant_reference((int32_t)v2, (uint64_t)(int64_t)v1);
        __asm__ volatile(XR_ASM("%0", "%3", "%4") XR_ASM("%1", "%0", "%4") XR_ASM("%2", "%1", "%0")
                         : "=&r"(s5), "=&r"(t5), "=&r"(u5) : "r"(a2), "r"(rs2));
        if (u5 != e5 || s5 != (uint64_t)(int64_t)v1 || t5 != (uint64_t)(int64_t)v2) mix_fail++;
    }

    // 4. timing (each region runs twice; second run is reported)
    uint64_t x = 1, s = 0, t = 0, c0, c1, dep_c = 0, ind_c = 0, add_c = 0;
    volatile uint64_t vacc = 123456, vrs2 = xrequant_pack(0x50000000, -9, 3, 1);
    uint64_t a = vacc, b = vrs2;
    for (int rep = 0; rep < 2; rep++) {
        c0 = rd_cycle();
        __asm__ volatile(R200(XR_ASM("%0", "%0", "%1")) : "+r"(x) : "r"(b));
        c1 = rd_cycle(); dep_c = c1 - c0;

        c0 = rd_cycle();
        __asm__ volatile(R200(XR_ASM("%0", "%1", "%2")) : "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); ind_c = c1 - c0;

        c0 = rd_cycle();
        __asm__ volatile(R200(XR_ASM("%1", "%2", "%3") "add %0, %0, %1\n") : "+r"(s), "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); add_c = c1 - c0;
    }

    int pass = (rand_fail == 0 && dep_fail == 0 && mix_fail == 0);
    printf("rand_fail=%d dep_fail=%d mix_fail=%d\n\r", rand_fail, dep_fail, mix_fail);
    printf("XR_DEP cycles=%d XR_INDEP cycles=%d XR_ADD cycles=%d (200 xrequant each; XR_ADD has 400 instr)\n\r",
           (int)dep_c, (int)ind_c, (int)add_c);
    printf("%s\n\r", pass ? "PASS" : "FAIL");
    (void)x; (void)s;
    return pass ? 0 : 1;
}
