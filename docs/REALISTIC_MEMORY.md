# DeiT-Tiny on CV-Wally with a realistic memory system

Earlier stages were ranked by Spike instruction counts on a core with an ideal memory (an 8 MB DTIM read in one cycle).
That memory cannot be built: real DTIMs are 4-64 KB, and 8 MB of SRAM is tens of mm^2 and cannot be read in one 1.8 ns
cycle. The ideal memory also hid the effect we most need to see: X3/X4 retired 1.12x fewer instructions than X1 but ran
only 1.009x fewer cycles on a tile. This page re-measures every version on a realistic memory system, in RTL, and
ranks the next optimizations by what the measurements say is the bottleneck.

Structure: [1. Method](#1-method) - [2. Baseline analysis](#2-baseline-analysis) -
[3. Optimizations](#3-optimizations) - [4. Summary](#4-summary) - [5. Reproducing](#5-reproducing).

## 1. Method

### 1.1 Memory system (CV-Wally config `rv64imc_mem`)
| Part | Setting | Why |
|---|---|---|
| Core | RV64IMC + xqmac8 + xrequant + ldpi with pointer forwarding (the X4 core) | superset: every software version runs on the same core |
| I-cache | 16 KB, 4-way, 64-byte lines | Wally's standard L1 size |
| D-cache | 16 KB, 4-way, 64-byte lines, write-back | Wally's standard L1 size |
| DTIM / IROM | none | |
| Main memory | 16 MB uncore RAM on the 64-bit AHB bus | holds code, weights (5.7 MB) and activations |
| Memory latency | 30 cycles for the first beat of a transfer, then 1 cycle per beat (8 beats per line) | 30 cycles at 550 MHz = 55 ns, a typical DRAM access |
| Counters | 32 hardware performance counters (HPM) | per-op stall breakdown (section 1.3) |

RTL changes (fork [`RachelYangZY/cvw`](https://github.com/RachelYangZY/cvw), branch `mem-base`):
- `src/uncore/ram_ahb.sv`: `RAM_LATENCY` now delays only the first beat of a burst (it used to delay every beat).
- `config/rv64imc_mem/config.vh`: the configuration above. The latency can be overridden with `+define+RAM_LAT=<n>`.
- New HPM event 25 (`csrc.sv`, wired through `controller`, `ieu`, `wallypipelinedcore`, `privileged`, `csr`): Decode
  stalls waiting on a `mul`/`xrequant` result (`MDUStallD & ~StallE`).
- Testbench: a `FASTSIM` build (`run_vcs --fast`) drops per-stage instruction-name decoding (1.7-2x faster), and two
  constructs that crashed VCS 2022.06 with this config were rewritten.

### 1.2 One-block estimate of the whole model
At about 25 K cycles/s (VCS on ws24), the whole model would take 15 h (B5) to 6 days (B0). DeiT-Tiny is a stem
(ops 0-7), 12 transformer blocks with identical shapes (block b = ops 8+52b .. 59+52b) and a head (ops 632-647), so
we simulate two programs per version, stem + block 0 (ops 0:60) and the head (ops 632:648):

    whole model = stem + 12 x block 0 + head          (for cycles and every counter)

Each program checks its last output against the TFLite golden bytes (`RESULT PASS` = bit-exact).
Validation on Spike, where the full model was also run (`tools/analysis/block_estimate.py --validate`):

| Version | Full-model instructions | One-block estimate | Error | Spread of the 12 block totals |
|---|---:|---:|---:|---:|
| B0 | 12,705,105,822 | 12,704,183,025 | -0.007% | 0.04% |
| B1 | 6,584,849,054 | 6,584,786,833 | -0.001% | 0.06% |
| X1 | 1,696,312,131 | 1,696,777,487 | +0.027% | 0.20% |
| B2 | 1,292,714,982 | 1,293,076,001 | +0.028% | 0.26% |
| X3 | 1,159,351,569 | 1,159,712,588 | +0.031% | 0.29% |
| B5 | 808,178,098 | 806,232,008 | -0.24% | 3.5% |

B5's blocks differ more because its softmax builds a per-row table whose length depends on the data. Cache behavior is
also the same in every block (same shapes and buffer layout), so the method carries over to cycles.
On RTL, retired instructions match Spike to within about 300 per program (the counter reads).

### 1.3 Stall breakdown
With `-DMODEL_HPM`, the program reads 9 HPM counters at every op boundary. Each cycle is either an instruction
retiring or one of these stalls:

| Column | Counter | Meaning |
|---|---|---|
| D$ miss | 15 | cycles the D-cache is fetching a line (or writing back a dirty one) |
| I$ miss | 18 | cycles the I-cache is fetching a line |
| load-use | 11 | an instruction needs the result of the load just before it |
| mul/xrq use | 25 (new) | an instruction needs a `mul`/`xrequant` result one cycle early |
| store | 12 | store stall |
| mispredict | 6 x 2 | branch direction mispredictions; each flushes the 2 younger instructions |
| other | remainder | jumps, CSR reads, overlap between the columns above |

## 2. Baseline analysis

### 2.1 Where the instructions go (Spike, whole model)
| Op kind | B0 instructions | B0 share | Work |
|---|---:|---:|---|
| FULLY_CONNECTED | 8,602 M | 67.7% | 1,046 M MACs |
| BATCH_MATMUL | 2,794 M | 22.0% | 179 M MACs |
| CONV_2D | 410 M | 3.2% | 29 M MACs |
| ADD, MUL, SQUARED_DIFFERENCE, SUB | 584 M | 4.6% | elementwise (LayerNorm, residuals) |
| SOFTMAX | 162 M | 1.3% | 12 x 3 x 197 rows of 197 |
| TRANSPOSE, SLICE, MEAN, GELU, others | 152 M | 1.2% | |
| **total** | **12,705 M** | | 1,254 M MACs, 10.1 instructions per MAC |

93% of the B0 instructions are in the three GEMM-type ops, at 10.1 instructions per MAC. That share is why the first
optimizations went into the GEMM inner loop (B1, X1). The non-GEMM ops are small in B0 and grow in share as GEMMs get
faster: 53% of X1's instructions (section 3.3).

### 2.2 Critical path (Design Compiler, SAED32 RVT, 550 MHz target, core without caches, flattened, `MAXOPT=1`)
| Core | Area (um^2) | Critical path | Slack at 550 MHz | Endpoint |
|---|---:|---:|---:|---|
| base (rv64imc) | 140,544 | 1.789 ns | 0.000 ns | multiplier partial-product register (`PP1M`) |
| X1 (+ xqmac8, xrequant) | 164,747 | 1.789 ns | 0.000 ns | xqmac8 product register (`prodM`) |
| X4 (+ ldpi, forwarding) | 173,521 | 1.791 ns | -0.002 ns | multiplier partial-product register (`PP1M`) |

All three critical paths have the same structure. The netlist is flattened, so this is read off the cell types and
net names in `results/rtl/synth/timing_*.rep`:
1. a register-number compare (XNOR into NAND4) in the forwarding logic,
2. a large buffer (fanout 37) driving the operand-forwarding mux (AO222),
3. a second buffer (fanout 25) into the multiplier's Booth recoding,
4. a full-adder tree and carry chain,
5. ending in the multiplier's pipeline register.

The cycle is set by the Execute-stage multiplier behind the forwarding mux. DC retimes it to exactly the target, and
a 600 MHz target fails (base: -79 ps). Our extensions sit in parallel with the multiplier: X4's ldpi forwarding adds
2 ps. So **frequency is not the lever**. The core runs at about 550 MHz with or without the extensions, and speedup
has to come from fewer cycles. Caches were not synthesized (as flip-flops they would dominate the area; real designs
use SRAM macros).

### 2.3 Cycles and stalls (RTL, realistic memory, one-block estimate)
| Version | Cycles | Instructions | CPI | D$ miss | mispredict | load-use | mul/xrq use | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | *running* | 12,705 M | | | | | | |
| X3 | 1,787.0 M | 1,159.7 M | 1.54 | 25.0% | 4.4% | 1.1% | 0.6% | 3.7% |
| B5 | 1,346.2 M | 806.2 M | 1.67 | 33.2% | 1.4% | 0.6% | 1.1% | 3.6% |

(Percentages are of all cycles; the rest retire instructions. I$ misses are 0.0%: the whole program fits in 16 KB.)

The D-cache has 10.5 M misses at 42.4 cycles each: the 30-cycle latency, 8 bus beats and the fill. That is
**447 M cycles, the same in X3 and B5**: the software work between them (elementwise ops, softmax, data movement)
removed instructions but not misses. In B5, FULLY_CONNECTED is 69% of all cycles, and 41% of FC cycles are D-cache
stalls:

| B5 op kind | Cycles | Share | CPI | Retiring | D$ miss | mispredict | other stalls |
|---|---:|---:|---:|---:|---:|---:|---:|
| FULLY_CONNECTED | 933.0 M | 69.3% | 1.82 | 54.9% | 40.9% | 1.0% | 3.2% |
| BATCH_MATMUL | 185.3 M | 13.8% | 1.35 | 74.2% | 16.4% | 2.4% | 7.0% |
| SOFTMAX | 89.4 M | 6.6% | 1.25 | 80.2% | 3.0% | 4.9% | 11.9% |
| ADD | 34.9 M | 2.6% | 1.37 | 73.1% | 12.3% | 0.4% | 14.2% |
| CONV_2D | 25.2 M | 1.9% | 1.76 | 56.8% | 38.3% | 0.8% | 4.1% |
| everything else | 78.4 M | 5.8% | | | | | |

Full tables per version: `results/rtl/block/`, produced by `block_estimate.py` (section 5).

## 3. Optimizations

Each step names the bottleneck it targets (with the measurement that shows it), the solution, its implementation, and
the improvement. "Cycles" are RTL cycles on the realistic memory system, whole model, one-block estimate.
Instruction counts are Spike, whole model.

### 3.1 B1: register-blocked scalar GEMM (software)
- **Bottleneck.** GEMM-type ops are 93% of B0's instructions at 10.1 instructions per MAC (section 2.1). The
  reference loop reloads both operands and recomputes addresses for every MAC.
- **Solution.** Compute a 2-row x 4-channel block of outputs per inner loop, so each loaded activation is used 4
  times and each weight twice. Fold the zero points into the bias.
- **Implementation.** `src/gen/gemm_core.h` (scalar path), `src/gen/ops_opt.c`.
- **Improvement.** Instructions 12,705 M -> 6,585 M (1.93x). Cycles: *running*.

### 3.2 X1: xqmac8 and xrequant (hardware)
- **Bottleneck.** After B1, FULLY_CONNECTED + BATCH_MATMUL are still 84.5% of instructions, and each MAC costs
  separate byte loads, a multiply and an add.
- **Solution.** `xqmac8`: an 8-lane int8 dot product in one single-cycle instruction (one 64-bit load feeds 8 MACs).
  `xrequant`: requantize an int32 accumulator to int8 (multiply, rounding shift, zero point, clamp) in one instruction.
- **Implementation.** `src/ieu/xqmac8.sv`, `src/mdu/xrequant.sv` (fork); `gemm_core.h` (`GEMM_XQMAC8`). See
  `results/rtl/stage2.md`, `stage3.md`.
- **Improvement.** Instructions 6,585 M -> 1,696 M (3.88x). One FC tile in RTL: 49,192 -> 6,718 cycles (7.3x). Area +3.3%
  (xqmac8) and +11.1% (xrequant). Cycles: *running*.

### 3.3 B2: elementwise fast path (software)
- **Bottleneck.** With the GEMMs 4x faster, the elementwise ops (ADD, MUL, SQUARED_DIFFERENCE) became 34% of X1's
  instructions: 584 M for about 5 M elements. The generic N-D broadcast loop costs 80-150 instructions per element
  (SQUARED_DIFFERENCE in the head: 5.70 M instructions for 37,824 elements).
- **Solution.** Recognize the common shapes (same shape, scalar or per-row broadcast) and run a flat loop with the
  requantization parameters hoisted.
- **Implementation.** `src/gen/ops_ew_opt.c`.
- **Improvement.** Instructions 1,696 M -> 1,293 M (1.31x). Cycles: *running*.

### 3.4 X3/X4: ldpi pre-increment load and pointer forwarding (hardware)
- **Bottleneck.** In the xqmac8 inner loop (6 loads, 8 xqmac8, 8 accumulating adds), every one of the 6 operand
  streams also needs an address add, plus one shared index update.
- **Solution.** `ldpi rd, imm(rs1)`: `rs1 += imm; rd = mem64[rs1]`, folding the pointer update into the load. X4
  forwards the updated pointer, so back-to-back ldpi on the same stream do not stall.
- **Implementation.** Fork branches `stage8-ldpi`, `x4-ldpi-fwd`; `docs/EXT_POSTINC.md`.
- **Improvement.** Instructions 1,293 M -> 1,159 M (1.12x). Cycles: X3 software on the X4 core, **1,787.0 M**.
  Area +5.3%.
- **What the realistic memory shows.** X3 has CPI 1.54, and 25% of all its cycles are D-cache misses (447 M cycles).
  Removing address adds cannot reduce those.

### 3.5 B5: non-GEMM kernels (software)
- **Bottleneck.** In X3, the non-GEMM ops take 36% of cycles (650 M, RTL). The largest are:

  | X3 op kind | Cycles | Notes |
  |---|---:|---|
  | SOFTMAX | 205 M | 10.7% of its cycles are mispredictions (data-dependent branches in the float32 emulation) |
  | ADD | 103 M | |
  | MUL | 82 M | |
  | TRANSPOSE | 82 M | byte-by-byte with a 5-D index |
  | MEAN | 61 M | |
  | SQUARED_DIFFERENCE | 51 M | |
  | SLICE | 45 M | byte-by-byte with a 5-D index |

- **Solution.**
  - TRANSPOSE/SLICE: merge contiguous dimensions and copy 8-byte words.
  - MEAN: row sums with `xqmac8` against 0x0101...01.
  - Elementwise ops: requantize with `xrequant`, and hoist operands broadcast along the inner axis.
  - SOFTMAX: run the exact float32 sequential sum in 64-bit fixed point with a branch-free round-to-nearest-even,
    and use a per-row output table (valid because the output is non-increasing in max - x).
  - Every kernel stays bit-exact (`tools/eval/ng_selftest.c` on random inputs; the full model checks all 1,000 logits).
- **Implementation.** `src/gen/ops_ng_opt.c`, `src/gen/ops_ew_opt.c` (`USE_XREQUANT`), `src/gen/xinsn.h`.
- **Improvement.** Instructions 1,159 M -> 808 M (1.43x). Cycles 1,787.0 M -> **1,346.2 M (1.33x)**.

  | Op kind | X3 cycles | B5 cycles | Speedup |
  |---|---:|---:|---:|
  | SOFTMAX | 205.2 M | 89.4 M | 2.3x |
  | ADD | 103.1 M | 34.9 M | 3.0x |
  | MUL | 82.1 M | 25.3 M | 3.2x |
  | TRANSPOSE | 81.8 M | 12.8 M | 6.4x |
  | MEAN | 60.7 M | 3.4 M | 18x |
  | SQUARED_DIFFERENCE | 50.6 M | 17.5 M | 2.9x |
  | SLICE | 45.1 M | 3.6 M | 12.6x |

  The cycle gain is smaller than the instruction gain because the D-cache stall cycles (447 M) did not change; they
  are now 33% of all cycles.

### 3.6 Next: B6, cache tiling of FULLY_CONNECTED (software, planned)
- **Bottleneck (measured).** FULLY_CONNECTED is 69% of B5's cycles, and 41% of those are D-cache stalls (382 M cycles,
  28% of the model). Per block, the four FC ops miss 768,362 times. The compulsory traffic (every weight, input and
  output byte read once) is only 16,368 lines, so the FC ops miss **47x more than necessary**.
- **Cause.** The kernel computes two activation rows against all N weight rows, then the next two rows. A weight
  matrix is 36-144 KB, larger than the 16 KB D-cache, so it is re-read from memory for each of the 99 row pairs:

  | FC op (block 0) | Weights | Predicted misses: 99 passes over the weights | Measured misses |
  |---|---:|---:|---:|
  | qkv (192 -> 576) | 108 KB | 171,072 | 198,719 |
  | proj (192 -> 192) | 36 KB | 57,024 | 65,461 |
  | fc1 (192 -> 768) | 144 KB | 228,096 | 265,874 |
  | fc2 (768 -> 192) | 144 KB | 228,096 | 238,308 |

  Weight re-streaming alone accounts for 89% of the measured misses.
- **Solution.** Tile over output channels. Pick NT channels whose weights plus two activation rows fit in about
  12 KB of the D-cache, `(NT + 2) x K <= 12 KB`. Run all 197 rows against one tile before moving to the next. The
  weights are then read once, and the activations once per tile.
- **Predicted improvement.** Per block, misses drop from 768 K to about 66 K, which saves about 29.5 M cycles per
  block. Whole model: about 1,346 M -> about 990 M cycles (about 1.36x), with no instruction change.

## 4. Summary
| Version | Type | Instructions (Spike) | Cycles (RTL, realistic memory) | CPI | Cycle speedup vs B0 |
|---|---|---:|---:|---:|---:|
| B0 | reference | 12,705 M | *running* | | |
| B1 | software | 6,585 M | *running* | | |
| X1 | hardware | 1,696 M | *running* | | |
| B2 | software | 1,293 M | *running* | | |
| X3 (on X4 core) | hardware | 1,159 M | 1,787.0 M | 1.54 | |
| B5 | software | 808 M | 1,346.2 M | 1.67 | |
| B6 | software (planned) | about 808 M | about 990 M (predicted) | | |

At 550 MHz, B5 runs one inference in 2.45 s on the realistic memory system.

## 5. Reproducing
```
# programs (WSL): stem + block 0 and head, with HPM readout; also runs them on Spike
scripts/rtl/build_block_wally.sh B0 B1 X1 B2 X3 B5
# ws24: compile the realistic-memory core once, upload, run in the background
build/w.sh checkout mem-base
build/w.sh compile rv64imc_mem rv64imc_mem_f --fast
build/w.sh push build/wally_model/{blk,head}_b5{,.memfile}
build/w.sh run rv64imc_mem rv64imc_mem_f blk_b5 mem_blk_b5      # and head_b5 -> mem_head_b5
build/w.sh fetch mem_blk_b5 results/rtl/block
# estimate and stall table
python3 tools/analysis/block_estimate.py B5=results/rtl/block/mem_blk_b5.log,results/rtl/block/mem_head_b5.log
# validate the estimator against full-model Spike logs
python3 tools/analysis/block_estimate.py --validate B5=results/model/B5.log
```
