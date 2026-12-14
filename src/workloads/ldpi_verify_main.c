/*
 * Directed + randomized verification of ldpi on the target (Spike).
 * For each case the loaded value and the updated pointer are compared with the plain C meaning:
 *   p = p + imm/8 words; v = *p.
 * Exit code (tohost): 1 = pass, 3 = failure.
 */
#include <stddef.h>
#include <stdint.h>

#include "htif_print.h"
#include "ldpi.h"

#ifndef LDPI_VERIFY_SEED
#define LDPI_VERIFY_SEED 1
#endif
#ifndef LDPI_VERIFY_N
#define LDPI_VERIFY_N 100000
#endif

#define WORDS 1024
static uint64_t buf[WORDS] __attribute__((aligned(8)));
static uint64_t rng_state = LDPI_VERIFY_SEED * 0x9e3779b97f4a7c15ULL + 1;
static uint64_t n_tests, n_fail;

static uint64_t rnd(void)
{
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545f4914f6cdd1dULL;
}

static void check(uint64_t got_v, uint64_t want_v, const uint64_t *got_p, const uint64_t *want_p, int id)
{
    n_tests++;
    if (got_v != want_v || got_p != want_p) {
        n_fail++;
        if (n_fail <= 10) {
            put_s("FAIL case="); put_u((uint64_t)id);
            put_s(" got="); put_x(got_v); put_s(" want="); put_x(want_v);
            put_s(" ptr_off="); put_i((int64_t)(got_p - buf));
            put_s(" want_off="); put_i((int64_t)(want_p - buf));
            flush_line();
        }
    }
}

int main(void)
{
    for (int i = 0; i < WORDS; i++) buf[i] = rnd();

    /* directed: every immediate used by the kernels and the encoding limits.
     * ldpi: ptr += imm; value = *ptr. */
    uint64_t v;
    const uint64_t *p;
    p = &buf[100]; LDPI(v, p, 8);     check(v, buf[101], p, &buf[101], 1);
    p = &buf[100]; LDPI(v, p, -8);    check(v, buf[99], p, &buf[99], 2);
    p = &buf[100]; LDPI(v, p, 0);     check(v, buf[100], p, &buf[100], 3);
    p = &buf[100]; LDPI(v, p, 2040);  check(v, buf[355], p, &buf[355], 4);
    p = &buf[500]; LDPI(v, p, -2048); check(v, buf[244], p, &buf[244], 5);
    p = &buf[0];   LDPI(v, p, 16);    check(v, buf[2], p, &buf[2], 6);

    /* directed: a streaming walk, as the GEMM loop does (back-to-back ldpi on the same pointer);
     * the pointer starts one word before buf[0] */
    p = (const uint64_t *)((uintptr_t)buf - 8);
    for (int i = 0; i < 512; i++) {
        uint64_t w = ldpi8(&p);
        check(w, buf[i], p, &buf[i], 7);
    }

    /* directed: a use of the loaded value in the next instruction and two interleaved streams */
    const uint64_t *q = (const uint64_t *)((uintptr_t)&buf[512] - 8);
    p = (const uint64_t *)((uintptr_t)buf - 8);
    uint64_t sum = 0, want = 0;
    for (int i = 0; i < 256; i++) {
        uint64_t a = ldpi8(&p), b = ldpi8(&q);
        sum += a ^ b;
        want += buf[i] ^ buf[512 + i];
    }
    check(sum, want, p, &buf[255], 8);
    check(0, 0, q, &buf[512 + 255], 9);

    /* random: random start, random choice among the supported immediates */
    for (int i = 0; i < LDPI_VERIFY_N; i++) {
        uint64_t r = rnd();
        int start = 256 + (int)(r % 512);
        p = &buf[start];
        switch ((r >> 20) & 3) {
        case 0: LDPI(v, p, 8);   check(v, buf[start + 1], p, &buf[start + 1], 10); break;
        case 1: LDPI(v, p, -8);  check(v, buf[start - 1], p, &buf[start - 1], 11); break;
        case 2: LDPI(v, p, 64);  check(v, buf[start + 8], p, &buf[start + 8], 12); break;
        default: LDPI(v, p, 0);  check(v, buf[start], p, &buf[start], 13); break;
        }
    }

    put_s("ldpi: tests="); put_u(n_tests); put_s(" failures="); put_u(n_fail); flush_line();
    put_s(n_fail ? "RESULT FAIL" : "RESULT PASS"); flush_line();
    tohost = n_fail ? 3 : 1;
    for (;;) {
    }
}
