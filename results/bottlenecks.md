# Bottlenecks after xqmac8 + xrequant (X1)

Source: `results/model/profile.md` (Spike, full DeiT-Tiny, bit-exact, 1,696,312,131 instructions for X1) and the RTL tile runs in `results/rtl/stage4.md` to `stage6.md`.

## Where X1's instructions go

| Op kind | X1 instructions (M) | % of X1 | Changed by B0 -> X1? |
|---|---:|---:|---|
| FULLY_CONNECTED | 624.1 | 36.8 | yes (8,602 M in B0) |
| ADD | 289.7 | 17.1 | no, identical in B0/B1/X1 |
| SOFTMAX | 162.4 | 9.6 | no |
| BATCH_MATMUL | 155.8 | 9.2 | yes |
| MUL | 151.1 | 8.9 | no |
| SQUARED_DIFFERENCE | 142.5 | 8.4 | no |
| TRANSPOSE | 58.6 | 3.5 | no |
| MEAN | 47.8 | 2.8 | no |
| SLICE | 33.0 | 1.9 | no |
| CONV_2D | 17.5 | 1.0 | yes |
| other (GELU, SUB, ...) | ~14 | ~0.8 | no |

GEMM kinds (FC, BMM, CONV) are 797 M instructions (47%); everything else is 899 M (53%) and was never optimized.

## Bottleneck 1: elementwise ops (ADD, MUL, SQUARED_DIFFERENCE)
583 M instructions, 34.4% of X1, the largest block after FC. `ew_run` in `src/gen/ops_ref.c` walks a generic broadcast index and calls a function pointer per element; each element does 1 to 3 TFLite fixed-point requantizations in scalar code. Same code in every configuration.
Candidate fixes, in order: (a) software fast path for the non-broadcast case; (b) use `xrequant` for the requantization steps (needs a check that its output mode can return an unclamped 32-bit value); (c) packed int8 elementwise instruction (only if (a) and (b) are not enough).

## Bottleneck 2: GEMM inner-loop overhead
GEMM kinds still cost 797 M / 1,254 M MACs = 0.64 instructions per MAC, against 0.125 if every instruction were an `xqmac8`. From the source of `gemm_nt_rows` (to be confirmed from the disassembly), each unrolled iteration has 8 `xqmac8`, 8 accumulate adds (one per `xqmac8`, because `xqmac8` writes `rd` instead of accumulating), 6 loads, and loop/pointer updates plus a taken branch. So fewer than half of the instructions in the loop are `xqmac8`.
Candidate fixes: accumulating `xqmac8` (removes the 8 adds; needs a third source or an internal accumulator, since the register file has two read ports), post-increment load/store, hardware loops, fused load+MAC.

## Bottleneck 3: taken-branch penalty
RTL tile CPIs are 1.04 (B1), 1.08 (X1MAC), 1.12 (X1), about 1 extra cycle per taken loop branch (static predictor). The shorter the loop body gets, the larger this share is (X1MAC and X1 CPI are higher than B1 for that reason).
Candidate fixes: more unrolling (software, free), then hardware loops.

## Bottleneck 4: softmax
162 M instructions (9.6%) in integer float32 emulation, bit-exact with TFLite. Candidate fix: software restructuring only; no hardware planned.

## Bottleneck 5: data movement (TRANSPOSE, SLICE, MEAN)
139 M instructions (8.2%). Candidate fix: fold into neighbouring ops or use word-wide copies (software).

## Plan (measurement -> proposal -> implementation -> evaluation)
1. Software for bottleneck 1 and 3, measured on Spike (instruction count) and in RTL (cycles).
2. RTL microbenchmarks for ADD, MUL, SQUARED_DIFFERENCE, SOFTMAX per element, to replace the CPI_other range in Stage 6.
3. Hardware: accumulating xqmac8 or post-increment, then hardware loops, each with Spike, RTL tile, synthesis area, accuracy.
4. Re-profile after each step to name the next bottleneck.

## Result of step 1: elementwise software fast path (S2)
New file src/gen/ops_ew_opt.c (linked by B1, X1MAC and X1; B0 stays the reference). Full model on Spike, logits bit-exact (0 mismatches, top-1 960 = golden). Old profile kept in esults/model_pre_ew/.

| Op kind | X1 (M) | B2 (M) |
|---|---:|---:|
| ADD | 289.7 | 77.5 |
| MUL | 151.1 | 64.2 |
| SQUARED_DIFFERENCE | 142.5 | 38.3 |
| Total | 1,696.3 | 1,292.7 (1.31x) |

Totals: B1 6,585 M -> B1EW 6,181 M (B2 is X1 plus this software fix). Stage 6 re-estimate (tools/analysis/stage6_estimate.py): B1EW -> B2 4.30x to 4.64x (B1 -> X1 was 3.46x to 3.82x), B0 -> B2 10.7x to 11.6x. The non-GEMM share of X1 fell from 53% to 38%.

New order of X1 instructions: FC 48%, BMM 12%, SOFTMAX 12.6%, ADD 6%, MUL 5%, TRANSPOSE 4.5%, MEAN 3.7%, SQDIFF 3.0%.
Next bottleneck: GEMM loop overhead (bottleneck 2) is now about 60% of X1, then softmax.

## Measured GEMM inner loop (X1MAC build, from model.dis, gemm_nt_rows, 0x800093c8-0x80009422)
One iteration computes 2 rows x 4 channels x 8 lanes = 64 MACs and is 31 instructions:

| Instructions | Count | Share | Which extension removes it |
|---|---:|---:|---|
| xqmac8 | 8 | 26% | (useful work) |
| accumulate dd after each xqmac8 | 8 | 26% | accumulating xqmac8 |
| address dd (one per stream, base + index) | 6 | 19% | post-increment load |
| index ddi (a5 += 8) | 1 | 3% | post-increment load |
| ld | 6 | 19% | (needed; fused load+MAC would merge some) |
| loop counter ddiw + lt | 2 | 6% | hardware loop |

The taken lt also costs 1 extra cycle on this core, so a hardware loop saves about 3 of 32 cycles per iteration (about 9%), post-increment saves 7 instructions (22%), an accumulating xqmac8 saves 8 (26%). If all three are built the loop shrinks from 31 to 14 instructions (about 2.2x on the GEMM loop). Hardware loops give the smallest gain of the three, so they should not go first.
