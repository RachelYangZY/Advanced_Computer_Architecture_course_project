// stage8_ldpi.c -- self-checking test for the ldpi RTL datapath (and for the Spike model).
// ldpi rd, imm(rs1):  rs1 += imm; rd = mem64[rs1]  (pre-increment; custom-1 opcode 0x2b, funct3 3)
// Expected output on a correct core:  walk_fail=0 ... PASS
//
//   1. directed immediates (+8, -8, 0, +2040, -2048): loaded value and updated pointer
//   2. streaming walk of 256 words (back-to-back ldpi on the same pointer)
//   3. use of the updated pointer by the next instruction (distance 1, 2, 3, 4): needs the Decode stall
//   4. use of the loaded value by the next instruction (load-use)
//   5. six interleaved streams feeding xqmac8 (the GEMM inner-loop pattern): dot product vs C reference
//   6. timing: 200 independent ldpi, 200 (ld + addi) pairs, and 200 ldpi into dependent adds

#include <stdio.h>
#include <stdint.h>
#include "../kernels/xqmac8.c"
#include "../kernels/ldpi.h"

#define R10(x) x x x x x x x x x x
#define R200(x) R10(R10(x)) R10(R10(x))

static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ volatile("csrr %0, mcycle" : "=r"(v)); return v; }

static uint64_t seed = 0x1234567887654321ull;
static uint64_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }

#define WORDS 1536
static uint64_t buf[WORDS] __attribute__((aligned(64)));

#define XQMAC8(rd, a, b) __asm__ volatile(".insn r 0x0b, 0, 0x2b, %0, %1, %2" : "=r"(rd) : "r"(a), "r"(b))

int main(void)
{
    int imm_fail = 0, walk_fail = 0, ptr_fail = 0, use_fail = 0, gemm_fail = 0;
    for (int i = 0; i < WORDS; i++) buf[i] = rnd();

    // 1. directed immediates
    {
        uint64_t v;
        const uint64_t *p;
        p = &buf[100]; LDPI(v, p, 8);     if (v != buf[101] || p != &buf[101]) imm_fail++;
        p = &buf[100]; LDPI(v, p, -8);    if (v != buf[99]  || p != &buf[99])  imm_fail++;
        p = &buf[100]; LDPI(v, p, 0);     if (v != buf[100] || p != &buf[100]) imm_fail++;
        p = &buf[100]; LDPI(v, p, 2040);  if (v != buf[355] || p != &buf[355]) imm_fail++;
        p = &buf[500]; LDPI(v, p, -2048); if (v != buf[244] || p != &buf[244]) imm_fail++;
    }

    // 2. streaming walk
    {
        const uint64_t *p = (const uint64_t *)((uintptr_t)buf - 8);
        for (int i = 0; i < 256; i++) {
            uint64_t w = ldpi8(&p);
            if (w != buf[i] || p != &buf[i]) walk_fail++;
        }
    }

    // 3. the updated pointer is read by the next instruction, at distance 1..4
    for (int i = 0; i < 200; i++) {
        int k = 10 + (int)(rnd() % 100);
        const uint64_t *p0 = &buf[k];
        uint64_t v, y1, y2, y3, y4;
        const uint64_t *p;
        uint64_t exp = (uint64_t)&buf[k + 1];
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n mv %2, %1\n" : "=&r"(v), "+r"(p), "=&r"(y1) : : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n nop\n mv %2, %1\n" : "=&r"(v), "+r"(p), "=&r"(y2) : : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n nop\n nop\n mv %2, %1\n" : "=&r"(v), "+r"(p), "=&r"(y3) : : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n nop\n nop\n nop\n mv %2, %1\n" : "=&r"(v), "+r"(p), "=&r"(y4) : : "memory");
        if (y1 != exp || y2 != exp || y3 != exp || y4 != exp) ptr_fail++;
    }

    // 3b. (X4 forwarding) the updated pointer as the second operand, in both operands, and together with the loaded value
    for (int i = 0; i < 200; i++) {
        int k = 10 + (int)(rnd() % 100);
        const uint64_t *p0 = &buf[k];
        const uint64_t *p;
        uint64_t v, y1, y2, y3, y4, y5, c = rnd();
        uint64_t np = (uint64_t)&buf[k + 1];
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n add %2, %3, %1\n" : "=&r"(v), "+r"(p), "=&r"(y1) : "r"(c) : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n nop\n add %2, %3, %1\n" : "=&r"(v), "+r"(p), "=&r"(y2) : "r"(c) : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n add %2, %1, %1\n" : "=&r"(v), "+r"(p), "=&r"(y3) : : "memory");
        p = p0;
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n nop\n add %2, %0, %1\n" : "=&r"(v), "+r"(p), "=&r"(y4) : : "memory");
        p = p0;
        // chain: the same pointer updated twice in a row, then used
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%1)\n .insn i 0x2b, 3, %0, 8(%1)\n mv %2, %1\n" : "=&r"(v), "+r"(p), "=&r"(y5) : : "memory");
        if (y1 != c + np || y2 != c + np || y3 != 2 * np || y4 != buf[k + 1] + np || y5 != np + 8) ptr_fail++;
    }

    // 4. the loaded value is used by the next instruction
    for (int i = 0; i < 200; i++) {
        int k = 10 + (int)(rnd() % 100);
        const uint64_t *p = &buf[k];
        uint64_t v, y;
        uint64_t c = rnd();
        __asm__ volatile(".insn i 0x2b, 3, %0, 8(%2)\n add %1, %0, %3\n" : "=&r"(v), "=&r"(y), "+r"(p) : "r"(c) : "memory");
        if (y != buf[k + 1] + c) use_fail++;
    }

    // 5. GEMM-style loop: 2 activation streams and 4 weight streams feeding xqmac8
    {
        const int kw = 24;   // 8-byte words per row, as for DeiT-Tiny FC1 (k = 192)
        const uint64_t *a0 = &buf[0], *a1 = &buf[kw], *w0 = &buf[2 * kw], *w1 = &buf[3 * kw], *w2 = &buf[4 * kw], *w3 = &buf[5 * kw];
        int64_t s[8] = {0}, e[8] = {0};
        for (int i = 0; i < kw; i++) {
            e[0] += xqmac8_reference(a0[i], w0[i]); e[1] += xqmac8_reference(a0[i], w1[i]);
            e[2] += xqmac8_reference(a0[i], w2[i]); e[3] += xqmac8_reference(a0[i], w3[i]);
            e[4] += xqmac8_reference(a1[i], w0[i]); e[5] += xqmac8_reference(a1[i], w1[i]);
            e[6] += xqmac8_reference(a1[i], w2[i]); e[7] += xqmac8_reference(a1[i], w3[i]);
        }
#define WB(p) ((const uint64_t *)((uintptr_t)(p) - 8))
        const uint64_t *pa0 = WB(a0), *pa1 = WB(a1), *pw0 = WB(w0), *pw1 = WB(w1), *pw2 = WB(w2), *pw3 = WB(w3);
        for (int i = 0; i < kw; i++) {
            uint64_t v0 = ldpi8(&pa0), v1 = ldpi8(&pa1);
            uint64_t u0 = ldpi8(&pw0), u1 = ldpi8(&pw1), u2 = ldpi8(&pw2), u3 = ldpi8(&pw3);
            int64_t r;
            XQMAC8(r, v0, u0); s[0] += r; XQMAC8(r, v0, u1); s[1] += r;
            XQMAC8(r, v0, u2); s[2] += r; XQMAC8(r, v0, u3); s[3] += r;
            XQMAC8(r, v1, u0); s[4] += r; XQMAC8(r, v1, u1); s[5] += r;
            XQMAC8(r, v1, u2); s[6] += r; XQMAC8(r, v1, u3); s[7] += r;
        }
        for (int j = 0; j < 8; j++) if (s[j] != e[j]) gemm_fail++;
    }

    // 6. timing (each region runs twice; second run is reported)
    uint64_t c0, c1, ldpi_c = 0, ldaddi_c = 0, dep_c = 0;
    uint64_t sum = 0;
    for (int rep = 0; rep < 2; rep++) {
        const uint64_t *p = (const uint64_t *)((uintptr_t)buf - 8);
        uint64_t t;
        c0 = rd_cycle();
        __asm__ volatile(R200(".insn i 0x2b, 3, %0, 8(%1)\n") : "=&r"(t), "+r"(p) : : "memory");
        c1 = rd_cycle(); ldpi_c = c1 - c0;

        const uint64_t *q = &buf[0];
        c0 = rd_cycle();
        __asm__ volatile(R200("ld %0, 0(%1)\n addi %1, %1, 8\n") : "=&r"(t), "+r"(q) : : "memory");
        c1 = rd_cycle(); ldaddi_c = c1 - c0;

        p = (const uint64_t *)((uintptr_t)buf - 8);
        c0 = rd_cycle();
        __asm__ volatile(R200(".insn i 0x2b, 3, %0, 8(%1)\n add %2, %2, %0\n") : "=&r"(t), "+r"(p), "+r"(sum) : : "memory");
        c1 = rd_cycle(); dep_c = c1 - c0;
    }

    int pass = (imm_fail == 0 && walk_fail == 0 && ptr_fail == 0 && use_fail == 0 && gemm_fail == 0);
    printf("imm_fail=%d walk_fail=%d ptr_fail=%d use_fail=%d gemm_fail=%d\n\r", imm_fail, walk_fail, ptr_fail, use_fail, gemm_fail);
    printf("LDPI_X200 cycles=%d LD_ADDI_X200 cycles=%d (400 instr) LDPI_ADD_X200 cycles=%d (400 instr)\n\r",
           (int)ldpi_c, (int)ldaddi_c, (int)dep_c);
    printf("%s\n\r", pass ? "PASS" : "FAIL");
    (void)sum;
    return pass ? 0 : 1;
}
