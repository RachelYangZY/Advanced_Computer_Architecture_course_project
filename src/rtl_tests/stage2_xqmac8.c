// stage2_xqmac8.c -- self-checking test for the xqmac8 RTL datapath (and for the Spike model).
// Expected output on a correct core:  rand_fail=0 dep_fail=0 chain_fail=0 ... PASS
//
//   1. random operands: instruction result vs xqmac8_reference() (the C oracle)
//   2. dependent use at distance 1, 2, 3 (forwarding from M and from W), consumer is add
//   3. xqmac8 feeding the next xqmac8 as source A and as source B (forwarding into the unit)
//   4. timing: 200 dependent xqmac8, 200 independent, and xqmac8 + dependent add (cycles per region)

#include <stdio.h>
#include <stdint.h>
#include "../kernels/xqmac8.c"

#define XQMAC8(rd, a, b) __asm__ volatile(".insn r 0x0b, 0, 0x2b, %0, %1, %2" : "=r"(rd) : "r"(a), "r"(b))

#define R10(x) x x x x x x x x x x
#define R200(x) R10(R10(x)) R10(R10(x))
#define XQ_ASM(dst, s1, s2) ".insn r 0x0b, 0, 0x2b, " dst ", " s1 ", " s2 "\n"

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }

static uint64_t seed = 0x1234567887654321ull;
static uint64_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }

int main(void)
{
    int rand_fail = 0, dep_fail = 0, chain_fail = 0;

    // 1. random operands and corner cases
    for (int i = 0; i < 2000; i++) {
        uint64_t a = rnd(), b = rnd(), r;
        if (i == 0) { a = b = 0x8080808080808080ull; }
        if (i == 1) { a = 0; b = ~0ull; }
        XQMAC8(r, a, b);
        if (r != (uint64_t)xqmac8_reference(a, b)) rand_fail++;
    }

    // 2. dependent add at distance 1, 2, 3
    for (int i = 0; i < 500; i++) {
        uint64_t a = rnd(), b = rnd(), c = rnd();
        uint64_t x, y1, y2, y3;
        uint64_t exp = (uint64_t)xqmac8_reference(a, b) + c;
        __asm__ volatile(
            ".insn r 0x0b, 0, 0x2b, %0, %4, %5\n add %1, %0, %6\n"
            : "=&r"(x), "=&r"(y1) : "r"(0), "r"(0), "r"(a), "r"(b), "r"(c));
        __asm__ volatile(
            ".insn r 0x0b, 0, 0x2b, %0, %3, %4\n nop\n add %1, %0, %5\n"
            : "=&r"(x), "=&r"(y2) : "r"(0), "r"(a), "r"(b), "r"(c));
        __asm__ volatile(
            ".insn r 0x0b, 0, 0x2b, %0, %3, %4\n nop\n nop\n add %1, %0, %5\n"
            : "=&r"(x), "=&r"(y3) : "r"(0), "r"(a), "r"(b), "r"(c));
        if (y1 != exp || y2 != exp || y3 != exp) dep_fail++;
    }

    // 3. xqmac8 -> xqmac8 chains (result used as source A, then as source B)
    for (int i = 0; i < 500; i++) {
        uint64_t a = rnd(), b = rnd(), c = rnd();
        uint64_t t, u, v, w;
        uint64_t e1 = (uint64_t)xqmac8_reference(a, b);
        uint64_t e2 = (uint64_t)xqmac8_reference(e1, c);
        uint64_t e3 = (uint64_t)xqmac8_reference(c, e2);
        __asm__ volatile(
            ".insn r 0x0b, 0, 0x2b, %0, %3, %4\n"
            ".insn r 0x0b, 0, 0x2b, %1, %0, %5\n"
            ".insn r 0x0b, 0, 0x2b, %2, %5, %1\n"
            : "=&r"(t), "=&r"(u), "=&r"(v) : "r"(a), "r"(b), "r"(c));
        w = t;
        if (w != e1 || u != e2 || v != e3) chain_fail++;
    }

    // 4. timing (each region runs twice; second run is reported)
    uint64_t x = 1, s = 0, t = 0, c0, c1, dep_c = 0, ind_c = 0, add_c = 0;
    volatile uint64_t va = 0x0102030405060708ull, vb = 0x0807060504030201ull;
    uint64_t a = va, b = vb;
    for (int rep = 0; rep < 2; rep++) {
        c0 = rd_cycle();
        __asm__ volatile(R200(XQ_ASM("%0", "%0", "%1")) : "+r"(x) : "r"(b));
        c1 = rd_cycle(); dep_c = c1 - c0;

        c0 = rd_cycle();
        __asm__ volatile(R200(XQ_ASM("%0", "%1", "%2")) : "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); ind_c = c1 - c0;

        c0 = rd_cycle();
        __asm__ volatile(R200(XQ_ASM("%1", "%2", "%3") "add %0, %0, %1\n") : "+r"(s), "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); add_c = c1 - c0;
    }

    int pass = (rand_fail == 0 && dep_fail == 0 && chain_fail == 0);
    printf("rand_fail=%d dep_fail=%d chain_fail=%d\n\r", rand_fail, dep_fail, chain_fail);
    printf("XQ_DEP cycles=%d XQ_INDEP cycles=%d XQ_ADD cycles=%d (200 xqmac8 each; XQ_ADD has 400 instr)\n\r",
           (int)dep_c, (int)ind_c, (int)add_c);
    printf("%s\n\r", pass ? "PASS" : "FAIL");
    (void)x; (void)s;
    return pass ? 0 : 1;
}
