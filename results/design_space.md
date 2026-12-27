# Design-space log

This is a development snapshot. For the final comparisons see [cached RTL](../docs/REALISTIC_MEMORY.md)
and [DC with SRAM](../docs/SYNTH_CACHE_CAMPAIGN.md). X9 and X10 are separate alternatives
based on X7. Cache-disabled synthesis does not establish their cost.

## Versions
One chain. A software change is B#, a hardware change is X#; the number is the cycle (measure the bottleneck, choose a plan, implement, verify, benchmark), and every version includes everything before it. Instruction counts are the full model on Spike; logits are bit-exact for all. Names are the `build_model.sh` / `run_model.sh` config names.

| Version | Type | Contents | Spike instr (M) | Status |
|---|---|---|---:|---|
| B0 | - | Reference kernels | 12,705 | done |
| B1 | software | B0 + optimized scalar GEMM (register blocking, zero points folded out) | 6,585 | done |
| X1MAC | hardware | B1 + xqmac8 (ablation: shows xqmac8 alone) | 1,846 | done |
| X1 | hardware | B1 + xqmac8 + xrequant | 1,696 | done |
| B2 | software | X1 + elementwise fast path (S2) | 1,293 | done |
| X3 | hardware | B2 + ldpi pointer-update load (pre-increment) in the GEMM loop (H3) | 1,159 | Spike done; RTL written, to be simulated on ws24 |
| X4 | hardware | X3 + forwarding of the ldpi pointer (removes the 2-cycle pointer stall found in X3 RTL: 601 cycles for 200 chained ldpi) | 1,159 (unchanged, GEMM loop does not chain) | RTL written (`x4-ldpi-fwd`), to be simulated on ws24 |
| B4 | software | X3 + next software fix (to be chosen after re-profiling) | - | planned |
| X5 | hardware | accumulating xqmac8 | - | planned |
| X6 | hardware | hardware loops | - | planned |

Side measurement: B1EW = B1 + the elementwise fast path (6,181 M, `results/model/profile.md`). It is the best software-only baseline, so hardware speedups can also be quoted against it; it is not part of the chain.
Pre-fix numbers are the original profile (`results/model_pre_ew/`).

One row per option tried or considered. "Final" = included in the final model. Every row points to the file holding its numbers. Add a row (including rejected options) whenever something is measured.

| ID | Option | Level measured | Speedup | Area / cost | Accuracy | Decision | Evidence |
|---|---|---|---|---|---|---|---|
| S1 | Software optimization (B0 -> B1) | Spike, RTL tile | tile 111,331 -> 46,456 cyc | none | identical logits (1000 imgs) | Final | results/rtl/stage4.md, results/accuracy.md |
| H1 | xqmac8 (X1MAC) | Spike, RTL tile, synth | tile 8.67x vs B1; model est. 3.25-3.55x | +3.3% (4,785 um2, hierarchical) | identical logits | Final | stage2/4/6/7.md |
| H2 | xrequant (X1) on top of xqmac8 | RTL FC tile, synth | tile 1.21x over X1MAC; model est. 1.07-1.08x | +11.1% (17,158 um2) | identical logits | TBD (see note) | stage3/5/6/7.md |
| H3 | Pointer-update load (`ldpi`, pre-increment) in the GEMM loop (config X3) | Spike, full model (ISA level) | B2 1,292.7 M -> X3 1,159.4 M instr (1.12x); RTL cycles TBD | RTL/area TBD (second regfile write port) | bit-exact (1000 logits, 0 mismatches) | RTL written, not yet simulated | results/model/profile.md, results/ldpi_verify.log, docs/EXT_POSTINC.md |
| H4 | Hardware loops (X6) | - | - | - | - | planned | - |
| H5 | W8A16 | - | - | - | - | optional | - |
| S2 | Elementwise fast path (ADD/MUL/SQDIFF): plain inner loop + 256-entry input-rescale tables (X1 -> B2; side config B1 -> B1EW) | Spike, full model | X1 1,696 M -> B2 1,293 M instr (1.31x); B1 6,585 M -> B1EW 6,181 M; ADD 289.7 -> 77.5 M, MUL 151.1 -> 64.2 M, SQDIFF 142.5 -> 38.3 M | +2 KB static tables, no hardware | bit-exact (1000 logits, 0 mismatches) | Final | results/bottlenecks.md, results/model/profile.md |
| H6 | Accumulating xqmac8 (X5) | - | - | - | - | planned | results/bottlenecks.md |
| S3 | More GEMM unrolling | - | - | none | - | planned | results/bottlenecks.md |

Note on H2: speedup per area of xrequant alone is about 0.96-0.97 at model level (estimate). Either keep it as the fastest configuration or replace it with a smaller design (H2b); the final choice is made once the 550/650 MHz synthesis results are in.

Rejected / not applicable (record the reason):
- Caches (pipelined, banked, non-blocking, prefetch): our rv64imc configuration has no caches (IROM/DTIM), so these need a different base configuration.
