# Final architecture and earlier design notes

The [paper](docs/report/main.pdf) and [configuration guide](docs/REPRODUCE.md) describe the final
builds. B0 and B1 use scalar RV64IMC. X1MAC adds only `xqmac8`, X1 adds `xrequant`.
These have two source operands and a write-only integer destination. The later extensions are
[`ldpi` and forwarding](docs/EXT_POSTINC.md), [X7 accumulators](docs/EXT_XACC.md),
and two **alternative** X7 derivatives: [X9](docs/EXT_PREFETCH.md) and [X10](docs/EXT_DUAL_ISSUE.md).
See [final memory and performance analysis](docs/REALISTIC_MEMORY.md) for the hardware/software mapping.

## Original plan and pilot experiments

The early X2 designation, build directories, and single-shift tile examples below describe development
history. For the implemented rounding behavior use [Xrequant semantics](#xrequant-semantics),
not the pilot formula. Different studies used different memory systems and compiler settings.

| ID | Processor/software configuration | Required status |
|---|---|---|
| B0 | RV64IMC with straightforward scalar kernels | Baseline |
| B1 | RV64IMC with software-optimized kernels | Required comparison |
| X1 | RV64IMC plus Xqmac and requantization support | Required extension |
| X2 | Optional extension selected after profiling X1 | Optional |

Each configuration must have its own build output directory:

```text
build/B0/
build/B1/
build/X1/
build/X2/
```

The benchmark runner must accept a configuration ID and never overwrite another
configuration's binary or measurements. Results should include the source
revision, compiler flags, simulator settings, input-data identifier, and date.
If a benchmark is missing, rerun the same configuration with the same manifest
instead of reconstructing it from memory.

## Model Selection And Quantization

The model is the application workload; the GEMM and other operators are the
computational kernels executed by the processor. A transformer is acceptable
because its inference can be quantized to W8A8: INT8 weights and INT8
activations, with wider integer accumulators. The target program must not depend
on floating-point hardware.
The model-selection check is:

1. Obtain a quantized LiteRT/TFLite model or quantize a model offline.
2. Verify its operator set and tensor types are supported by the planned
   integer kernels.
3. Compare a small extracted operator against a host-side integer reference.
4. Select a CNN fallback such as MobileNetV3-Large if transformer conversion
   or integer operator support becomes a project risk.

### Primary Workload Candidate: DeiT-Tiny

DeiT-Tiny is the selected primary workload candidate because it meets the
project's target range (about 5.7M parameters and 1.3 GMAC/inference) and its
projection layers provide a natural workload for Xqmac. Selection is
conditional on producing and validating a W8A8 implementation; the available
LiteRT artifact is FLOAT32 and is not itself suitable for the bare-metal target.

The first deliverable will be a quantized, host-verified DeiT Transformer block
with static weights and buffers. Full-model inference remains the goal, but is
not yet guaranteed: the feasibility gates are W8A8 conversion/accuracy,
integer support for the graph's operators, and target memory capacity. If these
gates fail, keep the complete-block plus two-major-operator deliverable and
document the measured reason full inference was infeasible. Do not silently
replace DeiT with the existing synthetic GEMM benchmark.

The pinned artifact, FlatBuffer inspection results, and next feasibility check
are recorded in `models/deit_tiny_patch16_224/README.md`.

The first model-shaped bare-metal workload is a Block 0 MLP `fc1` tile
(`deit-block0-mlp-fc1-tile-v1`): real W8A8 pilot weights, deterministic INT8
activations, host INT32 golden, and B0/B1/X1 Spike measurements documented in
`EXPERIMENTS.md`. Full-operator and full-block ports remain follow-on work.
Requantization is not yet part of the X1 implementation despite the eventual
X1 requirement.

Model files and conversion outputs are inputs to the experiment. The processor
work is the bare-metal kernels, ISA extension, simulator, and RTL changes that
execute those inputs.

## Xqmac8 Semantics

Xqmac8 uses two packed 64-bit source operands and a write-only destination (standard
two-read-port, one-write-port format; `rd` is never read):

```text
rd = sum(signed(rs1[8*i +: 8]) * signed(rs2[8*i +: 8])) for i = 0..7
```

Software accumulates with one ordinary `add` per instruction (`acc += xqmac8(a, b)`). An earlier
revision made `rd` also the accumulator input (`rd += ...`), which needs a third register-file read
port; it was changed to the form above, at the cost of one extra ALU instruction per `xqmac8`.

The byte at bits 7:0 is lane 0, and the byte at bits 63:56 is lane 7. Every
lane is interpreted as signed INT8. The eight products are sign-extended to INT64 and summed
(range +-131072, so the sum cannot overflow). The instruction does not saturate and does not use
floating point.

The software oracle is `src/kernels/xqmac8.c`, tested by `tests/test_xqmac8.c`. The
custom opcode encoding and Spike decoder integration are implemented in
`src/kernels/xqmac8_encoding.h` and `src/spike_ext/xqmac8_spike.cc`. The X1 GEMM kernel
(`int8_gemm_x1`) accepts a general `inner` dimension that is a multiple of 8
and issues `inner/8` Xqmac8 operations per output element.

## Scalar Requantization Semantics

Software requantization (pre-ISA) is implemented in `src/kernels/requantize.c`:

```text
tmp = (acc * multiplier + (1 << (shift - 1))) >> shift
out = sat_int8(tmp + zero_point)
```

- `acc` is a signed INT32 GEMM accumulator
- `multiplier` is a signed INT32 fixed-point factor
- `shift` is a non-negative arithmetic right shift
- `zero_point` is added after the shift
- saturation clamps to `[-128, 127]`
- no floating-point operations

The DeiT fc1 tile uses per-channel multipliers with a shared shift, generated
from pilot scales by `tools/extract/generate_fc1_requant_params.py`. B0/B1 keep this
scalar path. X1 replaces it with the custom `xrequant` instruction below.

## Chained MLP Workload Design

The Block 0 MLP chain (`src/workloads/deit_mlp_b0_main.c`, `src/workloads/deit_mlp_x1_main.c`)
is the first workload where operator outputs feed operator inputs:

```text
x[192] -> fc1 -> +bias_eff -> requant -> GELU LUT -> fc2 -> +bias_eff -> requant -> y[192]
```

Design decisions:

- **Asymmetric activations are handled offline.** TFLite computes
  `sum (x - zp_in) * w + bias`. The extractor folds the zero-point into the
  bias (`bias_eff = bias - zp_in * sum(w)`), so the on-target GEMM stays a
  plain INT8 dot product and Xqmac8 needs no zero-point support.
- **GELU is a 256-entry INT8->INT8 LUT**, generated offline, one load per
  element. No floating point on the target and no new instruction for it.
- **Per-channel requant, shared shift.** Multipliers are per output channel;
  the right-shift is common to a layer and capped at 31 so that
  `acc * multiplier` fits in 64 bits and the shift fits `xrequant`'s 8-bit
  field.
- **No repacking between layers on X1.** The INT8 activation vector is stored
  in an 8-byte-aligned `uint64_t` buffer, so its lanes already form Xqmac8
  operands; TFLite's `[N, K]` weight layout is already per-channel packed.
- **Per-stage functions are `noinline`** so Spike traces can be attributed to
  GEMM, fc1 requant, GELU and fc2 requant (`tools/analysis/spike_metrics.py`).

Tensor indices used by the extractors were checked against the model's op graph
(`tools/model/probe_mlp_ops.py`): fc1 184 -> 185, GELU 185 -> 186, fc2 186 -> 187
(not 188, which is the residual ADD output).

## Xrequant Semantics

```text
xrequant rd, rs1, rs2          # rd is write-only

acc  = signed32(rs1)
rs2[31:0]  = mult        (signed32)
rs2[39:32] = zero_point  (signed)
rs2[47:40] = shift field (signed int8, clamped to -31..31)
rs2[49:48] = mode (only bit 49 matters)
TFLite-exact:
  sh  = clamp(shift field, -31, 31)                    # TFLite's signed shift
  x   = acc << max(sh, 0)                              # 32-bit wrap, as TFLite
  v   = srdhm(x, mult) = (x*mult + nudge) / 2^31      # truncating; nudge = 2^30 or 1-2^30 by sign
  r   = max(-sh, 0)
  tmp = bit 49 = 0: (v + (1 << (r-1))) >> r            # round half up   (FULLY_CONNECTED, CONV_2D)
        bit 49 = 1: RoundingDivideByPOT(v, r)          # half away from zero (BATCH_MATMUL, ADD, ...)
rd   = sext_int8(sat_int8(tmp + zero_point))
```

Software encodes half-up as mode 1 and half-away as mode 2; mode 0 behaves as mode 1 and mode 3
as mode 2. **No operand value traps**: every `rs2` is defined, so the instruction needs no
exception path in hardware (an earlier revision raised illegal-instruction for mode 3 and for
shifts beyond 31; that was removed because neither the B0/B1 baselines nor TFLite check it, and it
would have added an Execute-stage exception to the core).

The first design (a single-rounding "mode 0", now removed) was not bit-exact against TFLite, which
rounds twice: the full-model logits differed (940 of 1000). The current definition reproduces
TFLite exactly, including TFLite multipliers with a left shift. The three pilot tile workloads
(fc1 requant tile, per-op tiles, MLP chain) use the same per-channel TFLite (multiplier, shift)
pairs on both sides (scalar `requantize_tfl_i32_to_i8` and `xrequant`), and the MLP chain now
matches the TFLite interpreter bit for bit. An earlier revision read `rd` as a control word (a third source
operand); the controls and the multiplier now share `rs2`, so the instruction has two sources and a
write-only destination. The generated kernels pack `rs2` once per output channel per op call
(once per op for BATCH_MATMUL), not once per output element. Oracle: `src/kernels/xrequant_ref.h`;
verification: `scripts/run/verify_isa.sh`.

Encoding (custom-0 family, distinct from Xqmac8 by `funct3`):

- opcode = `0x0b`, funct3 = `0x1`, funct7 = `0x2b`
- `xrequant a0, a1, a2` encodes as `0x56c5950b`

Software helpers: `src/kernels/xrequant_encoding.h`, `src/kernels/xrequant.h`.  
Spike decode/execute lives beside Xqmac8 in `src/spike_ext/xqmac8_spike.cc` and is loaded
with `--extension=xqmac8`.
