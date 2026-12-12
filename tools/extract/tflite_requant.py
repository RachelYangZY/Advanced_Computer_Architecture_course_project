"""TFLite-exact requantization helpers shared by the tile extractors.

multiplier_shift(): TFLite QuantizeMultiplier (Q31 multiplier in [2^30, 2^31) and a signed shift).
requant(): numpy version of the xrequant oracle (src/kernels/xrequant_ref.h): high multiply,
then a right shift that rounds half up (FC/CONV, mode 1) or half away from zero (mode 2).
Every shift is clamped to -31..31, as the instruction does.
"""

from __future__ import annotations

import math

import numpy as np


def multiplier_shift(real: float) -> tuple[int, int]:
    """Return (multiplier, shift) with real ~= multiplier / 2^31 * 2^shift (TFLite QuantizeMultiplier)."""
    if real == 0.0:
        return 0, 0
    frac, exp = math.frexp(real)
    mult = int(round(frac * (1 << 31)))
    if mult == (1 << 31):
        mult //= 2
        exp += 1
    if exp < -31:
        return 0, 0
    return mult, exp


def requant(acc, mult, shift, zp, half_away: bool = False) -> np.ndarray:
    """int8 = requant(acc, mult, shift, zp). mult and shift broadcast against acc (e.g. per column)."""
    acc = np.asarray(acc, dtype=np.int64)
    mult = np.asarray(mult, dtype=np.int64)
    sh = np.clip(np.asarray(shift, dtype=np.int64), -31, 31)
    left = np.maximum(sh, 0)
    r = np.maximum(-sh, 0)
    x = (acc << left) & 0xFFFFFFFF
    x = np.where(x >= (1 << 31), x - (1 << 32), x)
    ab = x * mult
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    n = ab + nudge
    v = np.where(n >= 0, n >> 31, -((-n) >> 31))
    v = np.where((x == -(1 << 31)) & (mult == -(1 << 31)), (1 << 31) - 1, v)
    rm1 = np.maximum(r - 1, 0)
    if half_away:
        mask = (np.int64(1) << r) - 1
        rem = v & mask
        thr = (mask >> 1) + (v < 0)
        t = (v >> r) + (rem > thr)
    else:
        t = np.where(r > 0, (v + (np.int64(1) << rm1)) >> r, v)
    return np.clip(t + zp, -128, 127).astype(np.int8)
