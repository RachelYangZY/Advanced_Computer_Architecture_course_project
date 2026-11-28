#ifndef REQUANTIZE_H
#define REQUANTIZE_H

#include <stdint.h>

/* Integer requantization matching the common gemmlowp/TFLite form:
 *
 *   rounded = (acc * multiplier + rounding) >> shift
 *   out     = sat_int8(rounded + zero_point)
 *
 * multiplier is a signed 32-bit fixed-point factor.
 * shift is a non-negative right shift.
 */
int8_t requantize_i32_to_i8(
    int32_t accumulator,
    int32_t multiplier,
    int shift,
    int32_t zero_point);

/* TFLite-exact scalar requantization (what the xrequant instruction computes, mode 1 = half-up,
 * FULLY_CONNECTED/CONV_2D): high multiply (gemmlowp SaturatingRoundingDoublingHighMul), then a
 * round-half-up right shift. shift is TFLite's signed shift, clamped to -31..31
 * (positive = left shift of the accumulator first). */
int8_t requantize_tfl_i32_to_i8(
    int32_t accumulator,
    int32_t multiplier,
    int shift,
    int32_t zero_point);

void requantize_i32_to_i8_vector(
    const int32_t *accumulators,
    int8_t *output,
    int count,
    int32_t multiplier,
    int shift,
    int32_t zero_point);

#endif
