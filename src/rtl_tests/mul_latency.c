// mul_latency.c -- straight-line (no loop, no branch) instruction-timing microbenchmark.
// Each region is 200 copies of one instruction pattern written in inline asm, so the
// compiler cannot fold it away and there is no loop branch to confuse the timing.
// Counters: mcycle / minstret (machine mode). Results: cycles and instructions per region.
//
// Patterns (a, b are run-time values read from volatiles):
//   ADD_DEP   : add x,x,b          each add needs the previous result
//   ADD_INDEP : add x,a,b          no instruction uses a previous result
//   MUL_DEP   : mul x,x,b          each mul needs the previous mul result
//   MUL_INDEP : mul x,a,b          no instruction uses a previous result
//   MUL_ADD   : mul t,a,b ; add s,s,t   an add that uses the mul result right away
//   MUL_NOP_ADD: mul t,a,b ; nop ; add s,s,t   one instruction between mul and its use

#include <stdio.h>
#include <stdint.h>

#define R5(x) x x x x x
#define R10(x) R5(x) R5(x)
#define R100(x) R10(x) R10(x) R10(x) R10(x) R10(x) R10(x) R10(x) R10(x) R10(x) R10(x)
#define R200(x) R100(x) R100(x)

static inline uint64_t rd_cycle(void) {
    uint64_t v;
    __asm__ volatile("csrr %0, mcycle" : "=r"(v));
    return v;
}
static inline uint64_t rd_instret(void) {
    uint64_t v;
    __asm__ volatile("csrr %0, minstret" : "=r"(v));
    return v;
}

static void report(const char *name, uint64_t c, uint64_t i, int n) {
    // n is the number of measured pattern instructions (200 or 400)
    printf("%s cycles=%d instret=%d (pattern instr=%d)\n\r", name, (int)c, (int)i, n);
}

int main(void) {
    volatile uint64_t va = 7, vb = 3;
    uint64_t a = va, b = vb;
    uint64_t x = 1, s = 0, t = 0;
    uint64_t c0, i0, c1, i1;

    // warm the instruction cache and counters: run each pattern once before measuring is
    // not done; the I-cache is cold for the first fetch, so every region runs twice and the
    // second run is reported.
    for (int rep = 0; rep < 2; rep++) {
        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("add %0, %0, %1\n") : "+r"(x) : "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("ADD_DEP     ", c1 - c0, i1 - i0, 200);

        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("add %0, %1, %2\n") : "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("ADD_INDEP   ", c1 - c0, i1 - i0, 200);

        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("mul %0, %0, %1\n") : "+r"(x) : "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("MUL_DEP     ", c1 - c0, i1 - i0, 200);

        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("mul %0, %1, %2\n") : "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("MUL_INDEP   ", c1 - c0, i1 - i0, 200);

        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("mul %1, %2, %3\n add %0, %0, %1\n") : "+r"(s), "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("MUL_ADD     ", c1 - c0, i1 - i0, 400);

        c0 = rd_cycle(); i0 = rd_instret();
        __asm__ volatile(R200("mul %1, %2, %3\n nop\n add %0, %0, %1\n") : "+r"(s), "=&r"(t) : "r"(a), "r"(b));
        c1 = rd_cycle(); i1 = rd_instret();
        if (rep) report("MUL_NOP_ADD ", c1 - c0, i1 - i0, 600);
    }
    printf("x=%d s=%d t=%d\n\r", (int)x, (int)s, (int)t);
    return 0;
}
