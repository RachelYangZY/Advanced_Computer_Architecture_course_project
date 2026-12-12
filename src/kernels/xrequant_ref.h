#ifndef XREQUANT_REF_H
#define XREQUANT_REF_H

/*
 * Software oracle for the xrequant instruction (pure C, host and target).
 *
 *   xrequant rd, rs1, rs2        rd is written only (never read)
 *
 *   acc  = sext32(rs1)
 *   rs2[31:0]   multiplier (signed)
 *   rs2[39:32]  zero point (signed)
 *   rs2[47:40]  shift field (signed int8, clamped to -31..31)
 *   rs2[49:48]  mode; only bit 49 matters
 *
 *   mode bit 49 = 0   TFLite, round-half-up right shift      (FULLY_CONNECTED, CONV_2D)
 *   mode bit 49 = 1   TFLite/gemmlowp, round-half-away shift (BATCH_MATMUL, ADD/MUL...)
 *   (the software encodings use mode 1 for half-up and mode 2 for half-away; mode 0 behaves as
 *    mode 1 and mode 3 as mode 2, so every operand value is defined and no operand traps)
 *
 *   sh = clamp(sext8(rs2[47:40]), -31, 31)         TFLite's signed shift
 *   x  = (int32)((uint32)acc << max(sh, 0))        32-bit wrap, as TFLite
 *   v  = srdhm(x, mult) = (x*mult + nudge) / 2^31, truncated toward zero,
 *        nudge = 2^30 if x*mult >= 0 else 1 - 2^30; INT32_MIN*INT32_MIN gives INT32_MAX
 *   r  = max(-sh, 0)
 *   half-up:   t = r ? (v + 2^(r-1)) >> r : v          (arithmetic shift)
 *   half-away: t = RoundingDivideByPOT(v, r)
 *   rd = sext8(clamp(t + zp, -128, 127))
 */

#include <stdint.h>

static inline int64_t xrequant_ref_srdhm(int32_t acc, int32_t mult)
{
    if (acc == INT32_MIN && mult == INT32_MIN) {
        return INT32_MAX;
    }
    int64_t ab = (int64_t)acc * (int64_t)mult;
    int64_t nudge = ab >= 0 ? ((int64_t)1 << 30) : (1 - ((int64_t)1 << 30));
    int64_t n = ab + nudge;
    return n >= 0 ? (n >> 31) : -((-n) >> 31);   /* truncate toward zero */
}

/* Returns the signed int8 result. Every rs2 value is defined. */
static inline int8_t xrequant_reference(int32_t acc, uint64_t rs2)
{
    int32_t mult = (int32_t)(uint32_t)rs2;
    int32_t zp = (int8_t)(rs2 >> 32);
    int half_away = (int)((rs2 >> 49) & 1);
    int sh = (int)(int8_t)(rs2 >> 40);
    if (sh > 31) sh = 31;
    if (sh < -31) sh = -31;
    int left = sh > 0 ? sh : 0, r = sh > 0 ? 0 : -sh;
    int32_t x = (int32_t)((uint32_t)acc << left);
    int64_t v = xrequant_ref_srdhm(x, mult);
    int64_t t;
    if (r == 0) {
        t = v;
    } else if (!half_away) {
        t = (v + ((int64_t)1 << (r - 1))) >> r;
    } else {
        int64_t mask = ((int64_t)1 << r) - 1;
        int64_t rem = v & mask;
        int64_t thr = (mask >> 1) + (v < 0 ? 1 : 0);
        t = (v >> r) + (rem > thr ? 1 : 0);
    }
    t += zp;
    if (t > 127) t = 127;
    if (t < -128) t = -128;
    return (int8_t)t;
}

#endif
