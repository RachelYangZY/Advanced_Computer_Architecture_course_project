#include "requantize.h"

int8_t requantize_i32_to_i8(
    int32_t accumulator,
    int32_t multiplier,
    int shift,
    int32_t zero_point)
{
    int64_t product = (int64_t)accumulator * (int64_t)multiplier;

    if (shift > 0) {
        const int64_t rounding = (int64_t)1 << (shift - 1);
        product = (product + rounding) >> shift;
    }

    product += zero_point;
    if (product > 127) {
        return 127;
    }
    if (product < -128) {
        return -128;
    }
    return (int8_t)product;
}

int8_t requantize_tfl_i32_to_i8(
    int32_t accumulator,
    int32_t multiplier,
    int shift,
    int32_t zero_point)
{
    if (shift > 31) {
        shift = 31;
    } else if (shift < -31) {
        shift = -31;
    }
    const int left = shift > 0 ? shift : 0;
    const int right = shift > 0 ? 0 : -shift;
    const int32_t x = (int32_t)((uint32_t)accumulator << left);

    int64_t high;
    if (x == INT32_MIN && multiplier == INT32_MIN) {
        high = INT32_MAX;
    } else {
        const int64_t ab = (int64_t)x * (int64_t)multiplier;
        const int64_t n = ab + (ab >= 0 ? ((int64_t)1 << 30) : (1 - ((int64_t)1 << 30)));
        high = n >= 0 ? (n >> 31) : -((-n) >> 31);   /* truncate toward zero */
    }
    int64_t result = right ? (high + ((int64_t)1 << (right - 1))) >> right : high;

    result += zero_point;
    if (result > 127) {
        return 127;
    }
    if (result < -128) {
        return -128;
    }
    return (int8_t)result;
}

void requantize_i32_to_i8_vector(
    const int32_t *accumulators,
    int8_t *output,
    int count,
    int32_t multiplier,
    int shift,
    int32_t zero_point)
{
    for (int index = 0; index < count; ++index) {
        output[index] = requantize_i32_to_i8(
            accumulators[index], multiplier, shift, zero_point);
    }
}
