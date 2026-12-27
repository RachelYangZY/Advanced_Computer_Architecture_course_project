# DeiT-Tiny on CV-Wally with a realistic memory system

Spike measures dynamic instructions, not CV-Wally cycles. The earlier RTL tile tests used an idealized
single-cycle memory. Neither captures the cost of moving model data through real caches. This page uses
cached RTL to estimate model cycles through X9 and evaluates X10 separately on directed tests and a GEMM tile.
Hardware costs come from Design Compiler, not the RTL simulator.

Structure: [1. Method](#1-method) - [2. Baseline analysis](#2-baseline-analysis) -
[3. Optimizations](#3-optimizations) - [4. Summary](#4-summary) - [5. Reproducing](#5-reproducing).

## 1. Method

### 1.1 Memory system (CV-Wally config `rv64imc_mem`)
| Part | Setting | Why |
|---|---|---|
| Core | RV64IMC + xqmac8 + xrequant + ldpi with pointer forwarding (X4) through B6 | X7/B8 use the X7 core; X9 and X10 are separate derivatives of X7 |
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
| B6 | 789,093,143 | 787,147,010 | -0.247% | 3.59% |
| X7 | 589,437,979 | 587,491,846 | -0.330% | 4.81% |
| B8 | 521,223,023 | 519,276,600 | -0.373% | 5.46% |

From B5 onward, softmax builds a per-row table whose length depends on the data. Repeated shapes and buffer
layouts motivate the cycle estimate, but the Spike error bounds neither cache variation nor RTL cycle error.
RTL CPI uses the estimated RTL `instret`, including instrumentation (B8: 519,288,290), not full-model Spike `instret`.

### 1.3 Stall breakdown
With `-DMODEL_HPM`, the program reads 9 HPM counters at every op boundary. We estimate the breakdown below
for the single-issue runs. Events can overlap; the remainder is not an independent stall counter.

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

### 2.2 Hardware cost (Design Compiler, SAED32 RVT, 550 MHz target)

**Cached comparison for submission.** The [Dec 25–28 campaign](SYNTH_CACHE_CAMPAIGN.md) includes I$ and D$
with SAED SRAM macros. Use `Cell Area`, critical path and slack from `results/rtl/synth/campaign/qor_<tag>.rep`
and slack-derived Fmax from `fmax_<tag>.rep`. Cell area is not routed die area. Logic is cell area minus the
common 2,410,521.54 µm² of macros, rounded after subtraction.

| Tag | MAXOPT | Cell area (µm²) | Logic (µm²) | Path (ns) | Slack (ns) | Fmax (MHz) |
|---|---:|---:|---:|---:|---:|---:|
| `base_cache_nopt` | 0 | 2,652,238 | 241,717 | 2.260 | −0.469 | 437.2 |
| `x7_cache_nopt` | 0 | 2,693,925 | 283,403 | 2.415 | −0.634 | 407.7 |
| `x9_cache_nopt` | 0 | 2,700,298 | 289,776 | 2.361 | −0.569 | 418.8 |
| `x10_cache_nopt` | 0 | 2,701,938 | 291,416 | 2.759 | −0.965 | 359.3 |
| `x7_cache_opt` | 1 | 2,696,872 | 286,351 | 1.789 | +0.000 | 550.0 |

At `MAXOPT=0` (no flatten/retime), X7 adds 41,686 µm² over base (+1.57% total, +17.25% logic);
X10 adds 8,013 µm² over X7 (+0.30% total, +2.83% logic). All four miss 550 MHz. Flattening and retiming
meet that target for X7; the optimized X7 row is not a matched baseline for unoptimized X10.

**Discard the earlier cache-disabled X9 and X10 comparisons.** Without D$, the X9 prefetcher was omitted.
Without I$, the peek-valid condition tied the X10 issue gate low. Neither netlist measures the enabled feature,
regardless of `MAXOPT`. The [Dec 28 X9 result](SYNTH_CACHE_CAMPAIGN.md) uses the clean prefetch branch.

**Historical core-only comparison (`MAXOPT=1`, no caches).** These runs isolate earlier ISA additions.

| Core | Area (um^2) | Critical path | Slack at 550 MHz | Endpoint |
|---|---:|---:|---:|---|
| base (rv64imc) | 140,544 | 1.789 ns | 0.000 ns | multiplier partial-product register (`PP1M`) |
| X1 (+ xqmac8, xrequant) | 164,747 | 1.789 ns | 0.000 ns | xqmac8 product register (`prodM`) |
| X4 (+ ldpi, forwarding) | 173,521 | 1.791 ns | -0.002 ns | multiplier partial-product register (`PP1M`) |
| X7 (+ 16 accumulators) | 180,773 | 1.788 ns | 0.000 ns | multiplier partial-product register (`PP1M`) |

For the flattened **base** core, the path is inferred from the cell types and
net names in `results/rtl/synth/timing_base.rep`:
1. a register-number compare (XNOR into NAND4) in the forwarding logic,
2. a large buffer (fanout 37) driving the operand-forwarding mux (AO222),
3. a second buffer (fanout 25) into the multiplier's Booth recoding,
4. a full-adder tree and carry chain,
5. ending in the multiplier's pipeline register.

The core-only X7 path also traverses a full-adder chain and ends at `PP1M[113]` (`timing_x7.rep`), but
its muxes and fanouts differ. At a separate 600 MHz target the base core missed timing by 79 ps
(`results/rtl/stage7.md`). These retimed paths do not
establish the critical path or achievable frequency of the cached, hierarchical builds.

### 2.3 Cycles and stalls (RTL, realistic memory, one-block estimate)
| Version | Cycles | Instructions | CPI | D$ miss | mispredict | load-use | mul/xrq use | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 15,826.9 M | 12,704.2 M | 1.25 | 5.0% | 5.9% | 0.2% | 0.1% | 8.5% |
| B1 | 7,559.3 M | 6,584.8 M | 1.15 | 5.9% | 1.6% | 0.3% | 0.0% | 4.9% |
| X1 | 2,365.3 M | 1,696.8 M | 1.39 | 18.9% | 4.4% | 0.8% | 0.3% | 3.3% |
| B2 | 1,926.2 M | 1,293.1 M | 1.49 | 23.2% | 4.1% | 1.0% | 0.5% | 3.7% |
| X3 | 1,787.0 M | 1,159.7 M | 1.54 | 25.0% | 4.4% | 1.1% | 0.6% | 3.7% |
| B5 | 1,346.2 M | 806.2 M | 1.67 | 33.2% | 1.4% | 0.6% | 1.1% | 3.6% |

(Later versions: section 3.)

(Percentages are of all cycles; I$ miss cycles round to 0.0%. Store stalls are omitted from this compact table.)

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
- **Improvement.** Instructions 12,705 M -> 6,585 M (1.93x). Cycles 15,826.9 M -> **7,559.3 M (2.09x)**; B0 also loses
  19% of its BATCH_MATMUL cycles to mispredicted branches, which the blocked loop removes.

### 3.2 X1: xqmac8 and xrequant (hardware)
- **Bottleneck.** After B1, FULLY_CONNECTED + BATCH_MATMUL are still 84.5% of instructions, and each MAC costs
  separate byte loads, a multiply and an add.
- **Solution.** `xqmac8`: an 8-lane int8 dot product in one single-cycle instruction (one 64-bit load feeds 8 MACs).
  `xrequant`: requantize an int32 accumulator to int8 (multiply, rounding shift, zero point, clamp) in one instruction.
- **Implementation.** `src/ieu/xqmac8.sv`, `src/mdu/xrequant.sv` (fork); `gemm_core.h` (`GEMM_XQMAC8`). See
  `results/rtl/stage2.md`, `stage3.md`.
- **Improvement.** Instructions 6,585 M -> 1,696 M (3.88x). On the earlier `rv64imc` FC tile, B1 → X1MAC → X1:
  49,192 → 8,098 → 6,718 cycles. Requantization fell from 36.8 to 14.7 instructions and 42.9 to 22.1 cycles
  per output (`results/rtl/stage5.md`). The separate hierarchical core-only area estimates were +3.3% for
  xqmac8 and +11.1% for xrequant (`results/rtl/stage7.md`). Cached model cycles 7,559.3 M -> **2,365.3 M
  (3.20x)**. D-cache stall cycles stay at 444–447 M through B5, so their share grows from 5.9% (B1) to 18.9% (X1).

### 3.3 B2: elementwise fast path (software)
- **Bottleneck.** With the GEMMs 4x faster, the elementwise ops (ADD, MUL, SQUARED_DIFFERENCE) became 34% of X1's
  instructions: 584 M for about 5 M elements. The generic N-D broadcast loop costs 80-150 instructions per element
  (SQUARED_DIFFERENCE in the head: 5.70 M instructions for 37,824 elements).
- **Solution.** Recognize the common shapes (same shape, scalar or per-row broadcast) and run a flat loop with the
  requantization parameters hoisted.
- **Implementation.** `src/gen/ops_ew_opt.c`.
- **Improvement.** Instructions 1,696 M -> 1,293 M (1.31x). Cycles 2,365.3 M -> **1,926.2 M (1.23x)**.

### 3.4 X3/X4: ldpi pre-increment load and pointer forwarding (hardware)
- **Bottleneck.** In the xqmac8 inner loop (6 loads, 8 xqmac8, 8 accumulating adds), every one of the 6 operand
  streams also needs an address add, plus one shared index update.
- **Solution.** `ldpi rd, imm(rs1)`: `rs1 += imm; rd = mem64[rs1]`, folding the pointer update into the load. X4
  forwards the updated pointer, so back-to-back ldpi on the same stream do not stall.
- **Implementation.** Fork branches `stage8-ldpi`, `x4-ldpi-fwd`; `docs/EXT_POSTINC.md`.
- **Improvement.** Instructions 1,293 M -> 1,159 M (1.12x). Cycles 1,926.2 M -> **1,787.0 M (1.08x)** (X3 software on
  the X4 core). Core-only area +5.3% vs X1.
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

### 3.6 B6: cache tiling of FULLY_CONNECTED and CONV_2D (software)
- **Bottleneck (measured on B5).** FULLY_CONNECTED is 69% of B5's cycles, and 41% of those are D-cache stalls (382 M
  cycles, 28% of the model). Per block, the four FC ops miss 768,362 times. The compulsory traffic (every weight,
  input and output byte read once) is only 16,368 lines, so the FC ops miss **47x more than necessary**.
- **Cause.** The kernel computes two activation rows against all N weight rows, then the next two rows. A weight
  matrix is 36-144 KB, larger than the 16 KB D-cache, so it is re-read from memory for each of the 99 row pairs:

  | FC op (block 0) | Weights | Predicted misses: 99 passes over the weights | Measured misses |
  |---|---:|---:|---:|
  | qkv (192 -> 576) | 108 KB | 171,072 | 198,719 |
  | proj (192 -> 192) | 36 KB | 57,024 | 65,461 |
  | fc1 (192 -> 768) | 144 KB | 228,096 | 265,874 |
  | fc2 (768 -> 192) | 144 KB | 228,096 | 238,308 |

  Weight re-streaming alone accounts for 89% of the measured misses.
- **Solution.** Tile over output channels. Pick NT channels (a multiple of 4) whose weights plus two activation rows
  fit in 8 KB, half of the D-cache: `NT = (8192 / K - 2)`, rounded down to a multiple of 4. All 197 rows run against
  one tile before the next tile starts, so each weight is read from memory once and the activations once per tile.
  CONV_2D (the patch embedding) builds all 196 im2col rows once (147 KB) and uses the same tiled loop.
  The budget comes from a sweep with Spike's cache model (same geometry, `scripts/run/tile_sweep.sh`), D-cache read
  misses of stem + block 0: B5 1,145,236; 4 KB 468,323; **8 KB 358,697**; 12 KB 386,536; 14 KB 456,933. Larger
  tiles leave too little room for the activation rows and outputs.
- **Implementation.** `src/gen/ops_opt.c`: `gemm_rows_tiled` and the CONV_2D im2col buffer, under `-DGEMM_TILE`
  (`GEMM_TILE_BYTES` overrides the 8 KB budget).
- **Improvement.** Instructions 808.2 M -> 789.1 M (Spike, bit-exact). Cycles 1,346.2 M -> **1,009.2 M (1.33x)**,
  close to the 990 M predicted. D-cache stall cycles 446.6 M -> 124.3 M. FC misses per block 768,362 -> 119,532
  (6.4x fewer): qkv 19,557, proj 6,129, fc1 27,286, fc2 66,560. fc2 is above the 66 K predicted for the whole block
  because its K = 768 allows only NT = 8, so the 151 KB of activations are re-read 24 times.

### 3.7 Bottleneck analysis after B6
B6 runs at CPI 1.28, and 78% of its cycles retire an instruction. The cache is no longer the main problem; the
instruction count is.

**Where the cycles go (RTL, whole model, 1,009.2 M cycles).**

| Op kind | Cycles | Share | CPI | Retiring | D$ miss | Mispredict | Other stalls |
|---|---:|---:|---:|---:|---:|---:|---:|
| FULLY_CONNECTED | 603.4 M | 59.8% | 1.22 | 81.7% | 10.9% | 3.0% | 4.4% |
| BATCH_MATMUL | 184.1 M | 18.2% | 1.34 | 74.7% | 16.6% | 2.4% | 6.3% |
| SOFTMAX | 89.4 M | 8.9% | 1.25 | 80.2% | 3.0% | 4.9% | 11.9% |
| ADD | 34.9 M | 3.5% | 1.37 | 73.1% | 12.3% | 0.4% | 14.2% |
| MUL | 25.3 M | 2.5% | 1.59 | 63.0% | 13.6% | 0.6% | 22.8% |
| CONV_2D | 19.1 M | 1.9% | 1.33 | 75.1% | 16.5% | 1.5% | 6.9% |
| everything else | 53.0 M | 5.3% | | | | | |
| **total** | **1,009.2 M** | | **1.28** | **78.0%** | **12.3%** | **2.8%** | **6.9%** |

("Other stalls" = load-use 0.9%, mul/xrequant use 1.4%, store 0.3%, and 4.3% not attributed by the counters, mostly
the 1-cycle fetch bubble of every correctly predicted taken branch.)

**Which instructions (Spike, stem + block 0, 84.3 M instructions).**

| Class | Share | | Function | Share |
|---|---:|---|---|---:|
| ALU (add, addi, shifts, ...) | 43.2% | | `gemm_nt_rows` (FC GEMM kernel) | 63.7% |
| load (incl. ldpi) | 22.5% | | `gemm_rows_tiled` (FC requantization) | 7.2% |
| xqmac8 | 19.5% | | `op_softmax_i8` | 7.0% |
| branch | 9.1% | | `op_bmm_i8` | 5.6% |
| store | 3.7% | | `gather`, `op_add_i8`, `im2col`, ... | 16.5% |
| xrequant 1.1%, mul 0.7%, divide 0.004% | 1.8% | | | |

One loop is 58.5% of all instructions: the FC kernel's 2-row x 4-channel inner loop, 24 instructions per 64 MACs:

    6 ldpi (2 activation rows, 4 weight rows) + 8 xqmac8 + 8 add (acc += dot product) + addiw + blt

The 8 `add`s (a third of the loop) exist only because `xqmac8` returns each dot product in a fresh register. The tile
cannot grow, because the 8 sums, 8 dot products, 6 pointers and loaded words already fill the register file.

**Cost of each instruction (RTL, measured with directed tests unless noted).**

| Instruction | Cycles | Extra cycles if the next instruction uses the result | Path |
|---|---:|---:|---|
| add, addi, logic, shift | 1 | 0 | ALU in Execute, forwarded from Memory |
| xqmac8 | 1 | 0 | in parallel with the ALU (`src/ieu/xqmac8.sv`) |
| ld, ldpi (D-cache hit) | 1 | +1 (load-use) | address in Execute, data in Memory; the ldpi pointer is forwarded like an ALU result (X4) |
| ld, ldpi (D-cache miss) | 40 (clean line) to 79 (dirty victim written back first); 48-53 average | | 30-cycle memory latency + 8 bus beats + fill |
| mul, mulw | 1 | +1 | 2-stage multiplier (Execute, Memory); 200 dependent `mul`: 401 cycles |
| xrequant | 1 | +1 | uses the multiplier's pipeline stages (`src/mdu/xrequant.sv`) |
| div, rem | about 34 (64-bit) | blocking | radix-4 divider, 2 bits per cycle (from the configuration; not measured). Only 3,135 per block: under 0.02% of cycles |
| branch, not taken | 1 | | static predictor: forward branches predicted not taken |
| branch taken backward, jal | 2 | | predicted taken in Decode: 1 fetch bubble |
| mispredicted branch, jalr | 3 | | resolved in Execute: 2 instructions flushed |

**Critical path.** The historical X4 core-only run (§2.2) ends at the multiplier's `PP1M` register, not
the iterative divider. That timing result motivates reducing cycles; it is not a cached X4 frequency measurement.

**Conclusion.** The largest item is the FC inner loop, 58.5% of instructions at 1 cycle each. The `add`s and the
2-row limit can only be removed in hardware: accumulators inside the MAC unit (X7).

### 3.8 X7: internal accumulators, xqmacc and xqmrd (hardware)
- **Bottleneck.** Section 3.7: FULLY_CONNECTED is 60% of cycles at CPI 1.22, and its inner loop needs 24
  instructions per 64 MACs, a third of them accumulating `add`s.
- **Solution.** Sixteen 32-bit accumulators inside the MAC unit. `xqmacc a, rs1, rs2` adds an 8-lane dot product to
  accumulator `a` and writes no register; `xqmrd rd, a` reads an accumulator and clears it. With 16 accumulators
  the kernel computes a 4-row x 4-channel tile: **8 ldpi + 16 xqmacc + 2 loop instructions per 128 MACs** (0.20
  instructions per MAC instead of 0.38).
- **Implementation.** `docs/EXT_XACC.md`. CV-Wally fork branch `x7-xacc`: decode in `controller.sv`; the dot product
  comes from the existing `xqmac8` unit in Execute; the accumulator file `src/mdu/xacc.sv` updates when the
  instruction leaves Memory (a flushed instruction changes nothing); `xqmrd` returns through the MDU result path, so
  a dependent instruction waits one cycle like after `mul`. Software: `gemm_nt_4rows` in `src/gen/gemm_core.h`.
  Spike model in `src/spike_ext/xqmac8_spike.cc`.
- **Verification.** Full model on Spike bit-exact; RTL directed test `src/rtl_tests/stage9_xacc.c` (all accumulators,
  wrap-around, back-to-back read after accumulate, no false register dependency, squashed instructions, GEMM kernel)
  PASS; 200 back-to-back `xqmacc` take 203 cycles; stem + block 0 and head on RTL bit-exact.
- **Cost.** Core-only `MAXOPT=1` area 173,521 -> 180,773 µm² (+4.2% over X4; 16 x 32 accumulator flip-flops,
  a 32-bit adder and the dot product register). Path 1.791 → 1.788 ns, still ending at the multiplier.
  For cached X7 versus base, including all preceding extensions, see §2.2.
- **Improvement.** Instructions 789.1 M -> 589.4 M (1.34x). Cycles 1,009.2 M -> **874.3 M (1.15x)**. FC
  603.4 M -> 472.7 M cycles.
- **What the measurement shows.** Cycles improved less than instructions because two things got worse:
  - D-cache stalls rose from 124.3 M to 182.6 M cycles. FC misses per block went from 119.5 K to 191.8 K, although
    the 4-row kernel reads each weight tile half as often. The kernel stores its 16 results into `acc_x4[4][1024]`
    (int32), whose rows are exactly 4 KB apart, the size of one D-cache way. All four rows map to the same cache
    sets, fill a whole set, and evict weight-tile lines.
  - FC mispredictions rose to 3.7% of FC cycles: the requantization loop clamps every output with two data-dependent
    branches.
  - BATCH_MATMUL did not change (184.0 M cycles): it still uses the `xqmac8` kernel at 0.77 instructions per MAC
    (FC: 0.29), and is now 21% of all cycles.

### 3.9 B8: BATCH_MATMUL on the accumulators, leaner requantization, cache-set fix (software)
- **Bottleneck (measured on X7).**

  | X7 op kind | Cycles | Share | Instructions per MAC | Requantization instructions per output |
  |---|---:|---:|---:|---:|
  | FULLY_CONNECTED | 472.7 M | 54.1% | 0.29 | 13 (incl. 2 clamp branches) |
  | BATCH_MATMUL | 184.0 M | 21.0% | 0.77 | 17 (incl. a `mul` for the zero point and 2 clamp branches) |

  plus the cache-set conflict of section 3.8 (D-cache stalls 20.9% of all cycles).
- **Solution.**
  - BATCH_MATMUL uses `gemm_nt_4rows`. B^T is padded with zero columns to a multiple of 4 (197 -> 200 for Q.K^T; the
    3 extra outputs are not stored).
  - The zero-point terms are folded once per column (`k.zp_a.zp_b - zp_a.colsum_j`) and once per row, so an output
    costs two loads, two adds and `xrequant`.
  - The clamp after `xrequant` is skipped when the activation range is the full int8 range, because `xrequant`
    already saturates to [-128, 127] (all FC and BMM ops in DeiT-Tiny).
  - `acc_x4` rows are 4 KB + 64 bytes apart, so they map to different cache sets.
- **Implementation.** `src/gen/ops_opt.c` under `-DBMM_XACC` (B8 = X7 + `-DBMM_XACC`; runs on the X7 core).
- **Improvement.** Instructions 589.4 M -> 521.2 M (1.13x, Spike, bit-exact). Cycles 874.3 M -> **749.6 M (1.17x)**.

  | | X7 | B8 | |
  |---|---:|---:|---:|
  | BATCH_MATMUL cycles | 184.0 M | 124.7 M | 1.48x |
  | FULLY_CONNECTED cycles | 472.7 M | 407.9 M | 1.16x |
  | D-cache stall cycles | 182.6 M | 130.8 M | |
  | FC misses per block | 191.8 K | 133.6 K | |
  | Requantization loop (FC / BMM), instructions per output | 13 / 17 | 11 / 10 | |

### 3.10 Bottleneck analysis after B8
B8 runs at CPI 1.44 (749.6 M cycles; projected 1.36 s at the optimized cached X7's 550 MHz).

| Op kind | Cycles | Share | CPI | Retiring | D$ miss | mul/xrq/xqmrd use | load-use | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FULLY_CONNECTED | 407.9 M | 54.4% | 1.43 | 69.8% | 18.6% | 2.0% | 2.0% | 7.6% |
| BATCH_MATMUL | 124.7 M | 16.6% | 1.50 | 66.8% | 21.4% | 3.0% | 1.2% | 7.6% |
| SOFTMAX | 89.4 M | 11.9% | 1.25 | 80.2% | 3.0% | 0.5% | 4.8% | 11.5% |
| ADD, MUL, SQUARED_DIFFERENCE | 77.7 M | 10.4% | 1.49 | | | | | |
| GELU, CONV_2D, TRANSPOSE, others | 49.9 M | 6.7% | | | | | | |
| **total** | **749.6 M** | | **1.44** | **69.3%** | **17.4%** | **2.7%** | **2.3%** | **8.3%** |

Instruction mix (Spike, stem + block 0): xqmacc 29.1%, ALU 28.4%, load 24.1%, branch 9.5%, store 5.2%, xrequant
1.7%, xqmrd 0.9%, mul 0.8%. The 26-instruction `xqmacc` loop is 47% of all instructions.

The remaining cycles, largest first:
1. **Retiring instructions, 69%.** Mostly the `xqmacc` loop at 1 instruction per cycle: 16 MAC instructions and
   8 loads per 128 MACs. Fewer cycles here need more work per instruction or more than one instruction per cycle.
2. **D-cache misses, 17.4% (130.8 M cycles):** FC 75.9 M, BMM 26.7 M. These are sequential streams (weight tiles,
   activation rows re-read per tile). A stream prefetcher could overlap some fill latency with computation;
   the existing cache blocks on demand misses.
3. **Taken-branch bubbles and other unattributed cycles, about 7%:** every loop iteration pays one fetch bubble for
   its backward branch with the static predictor.
4. **Result-use stalls, 5%:** loads used by the next instruction (2.3%), and `xqmrd`/`xrequant`/`mul` results used
   by the next instruction (2.7%; e.g. each `xqmrd` result is stored at once).
5. **SOFTMAX (11.9%) and the elementwise ops (10.4%)**, now a fifth of the model.

### 3.11 X9: multi-stream next-line D$ prefetch (hardware)
- **Bottleneck.** After B8, D$ miss stalls are 17.4% of cycles (130.8 M), mostly sequential FC/BMM streams.
- **Idea.** Eight hardware streams (one per GEMM pointer) prefetch line L+1 into the D$ while the CPU runs, using the
  shared AHB fill path. Details: `docs/EXT_PREFETCH.md`. Fork branch `x9-dstream`.
- **Correctness.** Non-blocking (the CPU keeps running during a prefetch) is bit-exact on `stage9_xacc`, head and
  blk with the `+define+X9CHECK` testbench checkers on and zero reports (fill vs RAM, duplicate line, multi-way hit,
  shadow-memory load check). The earlier blk livelock was a false miss: PREFETCH_CHECK kept the prefetch set on the
  SRAM address, so a load/store that entered M during CHECK saw the wrong set's tags when CHECK skipped back to
  ACCESS, missed on a resident line, and filled a duplicate copy (stack line, then a bad return address -> PC 0).
  CHECK now reads NextSet (fork `4d48ffa`). See `docs/EXT_PREFETCH.md`.
- **Cycles (one-block estimate, same B8 binaries).**

  | | B8 (X7 core) | X9 blocking | X9 non-blocking | |
  |---|---:|---:|---:|---:|
  | Whole-model cycles | 749.6 M | 771.1 M | **744.3 M** | 1.007x vs B8 |
  | D$ miss count (dcm) | 2.66 M | 1.64 M | 1.76 M | |
  | D$ stall cycles (dcs) | 130.8 M | 152.3 M | 125.5 M | |
  | CPI | 1.44 | 1.48 | 1.43 | |

  Blocking prefetch cuts misses but the pipe waits on every prefetch, so stalls rise. Non-blocking hides part of
  the latency: misses fall 34% and stall cycles 4%. A demand access can still wait on an in-flight 8-beat
  prefetch (about 37 cycles). The counters do not separate late, useful and unused fills; see [X9](EXT_PREFETCH.md).
- **Cost.** The clean cached X9 includes an eight-stream tracker and 528 macros. It adds 6,373 µm²
  over X7 (+0.24% total, +2.25% logic). The old `qor_x9.rep` omitted the prefetcher (§2.2).
- **Verdict.** Non-blocking X9 has the lowest model cycle estimate at 744.3 M (21.26x vs B0), but only 0.7%
  fewer cycles than B8. At a common clock performance per area improves 0.47%. At inferred clocks the
  projected advantage is 3.2%, largely due to a different fetch path; this is not a measured time gain.
  Hiding more latency needs prefetching further ahead (L+2 or more) or a fill that does not block demand hits.

### 3.12 X10: limited dual-issue `ldpi` ∥ `xqmacc` (hardware)
- **What.** Fork `x10-dual-issue` (`0e2a575`) extends X7, not X9. Only `ldpi` in Decode can pair with an
  adjacent independent `xqmacc` in Fetch, subject to I$ peek, alignment and hazard checks. Ordinary `ld` cannot.
- **Directed RTL.** `results/rtl/runs/stage10_t3_{off,on}.log` both report PASS. The warm independent
  loop took 1,605 → 1,405 cycles (1.14×); the dependent loop stayed at 1,608. That is one cycle **saved**
  per independent iteration, not 2 IPC: each of the 200 iterations includes five other instructions.
- **Warm 4×16×192 tile.** The initial 3,199 vs 4,729 comparison mixed compiler settings and schedules.
  [Matched X7/X10 controls](EXT_DUAL_ISSUE.md) show stock `-O2` taking 3,199 cycles on both cores.
  Rescheduling at `-O2` gives 4,006 on both because all eight MACs miss the word-alignment gate.
  With four-byte alignment, the same binary takes 3,998 → 3,354 cycles. Saving 644 cycles cannot cover
  the 799-cycle scheduling cost. All eight control runs report `gemm_fail=0`.
- **Cost and scope.** With caches and `MAXOPT=0`, X10 adds 8,013 µm² over X7 and Fmax falls from 407.7 to
  359.3 MHz (§2.2). The directed result warrants further scheduling tests, but the tested schedule did not
  improve the tile. **No X10 whole-model or block/head estimate was run.**

## 4. Summary
| Version | Type | Instructions (full Spike) | Cycles (RTL estimate) | RTL CPI | Cycle speedup vs B0 | Change |
|---|---|---:|---:|---:|---:|---|
| B0 | reference | 12,705 M | 15,826.9 M | 1.25 | 1.00x | |
| B1 | software | 6,585 M | 7,559.3 M | 1.15 | 2.09x | register-blocked scalar GEMM |
| X1 | hardware | 1,696 M | 2,365.3 M | 1.39 | 6.69x | xqmac8, xrequant |
| B2 | software | 1,293 M | 1,926.2 M | 1.49 | 8.22x | elementwise fast path |
| X3 (on X4 core) | hardware | 1,159 M | 1,787.0 M | 1.54 | 8.86x | ldpi, pointer forwarding |
| B5 | software | 808 M | 1,346.2 M | 1.67 | 11.76x | non-GEMM kernels |
| B6 | software | 789 M | 1,009.2 M | 1.28 | 15.68x | cache tiling |
| X7 | hardware | 589 M | 874.3 M | 1.49 | 18.10x | 16 internal accumulators |
| B8 | software | 521 M | 749.6 M | 1.44 | 21.11x | BMM on accumulators, leaner requantization |
| X9 (blocking) | hardware | 521 M | 771.1 M | 1.48 | 20.53x | 8-stream D$ prefetch, pipe waits on each fill |
| X9 (non-blocking) | hardware | 521 M | **744.3 M** | 1.43 | **21.26x** | same prefetcher, CPU runs during fills |
| X10 (dual-issue) | hardware | — | not run | — | — | directed loop and tile only (§3.12) |

X9 uses the unchanged B8 binary. Ranks above compare cycles, not time at different clocks. **B8 on X7**
has both a model estimate and cached synthesis. As a projection, pairing B0 with base and B8 with X7 at
`MAXOPT=0` gives `21.11 × (407.7 / 437.2) ≈ 19.69×` time speedup, or **19.38×** after dividing by
the total cell-area ratio `2,693,925 / 2,652,238`. This assumes the X4 superset running B0 has base-like
cycles and keeps RAM latency fixed in cycles; it is not a timed silicon measurement.

## 5. Reproducing
From the repository root, use Bash with the project toolchain and CV-Wally checkout. The workstation
examples require the configured course host (`scripts/ws/ws.sh setup`), VCS and the matching fork branches.

```bash
# programs (WSL): stem + block 0 and head, with HPM readout; also runs them on Spike
bash scripts/rtl/build_block_wally.sh B0 B1 X1 B2 X3 B5 B6 X7 B8
# ws24: compile the realistic-memory core once, upload, run in the background
ws() { bash scripts/ws/ws.sh "$@"; }
ws checkout mem-base
ws compile rv64imc_mem rv64imc_mem_f --fast
ws push build/wally_model/{blk,head}_b5{,.memfile,.objdump.addr,.objdump.lab}
ws run rv64imc_mem rv64imc_mem_f blk_b5 mem_blk_b5
ws run rv64imc_mem rv64imc_mem_f head_b5 mem_head_b5
ws progress
# Once both runs finish with RESULT PASS:
ws fetch mem_blk_b5 results/rtl/block
ws fetch mem_head_b5 results/rtl/block
# estimate and stall table; per-op D-cache misses
python3 tools/analysis/block_estimate.py B5=results/rtl/block/mem_blk_b5.log,results/rtl/block/mem_head_b5.log
python3 tools/analysis/op_misses.py B5=results/rtl/block/mem_blk_b5.log
# validate the estimator against full-model Spike logs
python3 tools/analysis/block_estimate.py --validate B5=results/model/B5.log
# hot loops and instruction classes (Spike); tile-size sweep (Spike cache model)
bash scripts/run/hot_paths.sh B6 X7 B8
CFG=B6 bash scripts/run/tile_sweep.sh 4096 8192 12288 14336
# X7 and B8
OPT=-O2 bash scripts/rtl/build_wally_prog.sh src/rtl_tests/stage9_xacc.c build/wally_progs_imc rv64imc_zicsr lp64
ws push build/wally_progs_imc/stage9_xacc{,.memfile,.objdump.addr,.objdump.lab}
ws push build/wally_model/{blk,head}_b8{,.memfile,.objdump.addr,.objdump.lab}
ws checkout x7-xacc
ws compile rv64imc_mem rv64imc_xacc_f --fast
ws run rv64imc_mem rv64imc_xacc_f stage9_xacc xacc_stage9_xacc
ws run rv64imc_mem rv64imc_xacc_f blk_b8 xacc_blk_b8
ws run rv64imc_mem rv64imc_xacc_f head_b8 xacc_head_b8
# After those runs finish, repeat with the same binaries on non-blocking X9
ws checkout x9-dstream
ws compile rv64imc_mem rv64imc_dstream_f --fast --define +define+X9CHECK
ws run rv64imc_mem rv64imc_dstream_f stage9_xacc dstream_nb_stage9
ws run rv64imc_mem rv64imc_dstream_f blk_b8 dstream_blk_b8_x9nb
ws run rv64imc_mem rv64imc_dstream_f head_b8 dstream_head_b8_x9nb
```

Use `ws fetch <tag> results/rtl/block` after each block/head run finishes. See [X9](EXT_PREFETCH.md)
for commands to recompute the estimates locally, [X10](EXT_DUAL_ISSUE.md) for its tests and
[the synthesis campaign](SYNTH_CACHE_CAMPAIGN.md) for cache configurations and SRAM prerequisites.
