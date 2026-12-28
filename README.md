# Quantized DeiT-Tiny on bare-metal RV64IMC

Advanced Computer Architecture · [Report (PDF)](docs/report/main.pdf) · [LaTeX](docs/report/main.tex) · [Final slides](docs/report/slides.pdf) · [Reproduce](docs/REPRODUCE.md) · [Grading checklist](SUBMISSIONS.md) · [Requirements](docs/project-requirements.md)

We run all 648 operators of DeiT-Tiny (5.7 M parameters, 1.254 GMAC per image) on bare-metal RV64IMC with INT8 weights and activations, static buffers and no floating-point or vector hardware. **We recommend B8 software on the X7 core.** Packed arithmetic and local accumulators reduce instruction count; reusing weights in cache keeps memory stalls from consuming those gains.

## What did we measure?

- **7.32× kernel cycle speedup — measured in RTL.** On the same [FC1 tile](results/rtl/stage5.md) with single-cycle local memory, optimized scalar code (B1) takes 49,192 cycles. Packed dots (X1MAC) reduce this to 8,098; hardware requantization (X1) brings it to 6,718. All three match the reference for 64 INT32 accumulators and 64 INT8 outputs. This exceeds the [2× kernel target](docs/project-requirements.md#5-required-quantitative-targets) without extrapolation.
- **23.53× segment cycle speedup — measured in cached RTL.** The stem and first complete transformer block take [1,880,250,459 cycles on B0/X4](results/rtl/block/mem_blk_b0.log) and [79,902,351 on B8/X7](results/rtl/block/xacc_blk_b8.log). Both match all 37,824 output bytes. This includes software and hardware changes.
- **24.38× fewer instructions — measured in Spike.** Over all 648 operators, [B0](results/model/B0.log) retires 12,705,105,822 instructions and [B8](results/model/B8.log) retires 521,223,023. Both match all 1,000 reference logits for the benchmark image. Spike does not measure pipeline or memory stalls.
- **21.11× model cycle speedup — estimated from RTL.** The [cached runs](results/rtl/block/) give 15,826.9 M cycles for B0 versus 749.6 M for B8 using `stem + 12 × block 0 + separately initialized head`. Only the encoder block is repeated. This is not a continuous full-model RTL trace.

See [Figure 1, page 4](docs/report/main.pdf#page=4) for the five-stage processor, caches and custom datapaths. The report separates [verification](docs/report/main.pdf#page=4), [performance](docs/report/main.pdf#page=5), [design alternatives](docs/report/main.pdf#page=6) and [hardware cost](docs/report/main.pdf#page=8).

## What changed performance?

- **Scalar arithmetic and loads.** Fully connected layers, batched matrix multiplication and convolution account for 93% of baseline instructions. Register blocking (B1) cuts the [full-model count](results/model/profile.md) from 12.71 B to 6.58 B. The eight-lane signed dot product `xqmac8` (X1MAC) brings it to 1.85 B; fixed-point `xrequant` (X1) to 1.70 B. X1 reduces fully connected instructions **7.50× vs B1**.
- **Data movement and accumulation.** Once arithmetic shrinks, D-cache stalls account for a third of B5 cycles. [Reusing 8 KiB weight tiles](docs/REALISTIC_MEMORY.md) cuts estimated cycles by 25.0% for just 2.4% fewer instructions, without changing hardware. X7's 16 local sums allow a larger 4×4 output tile. B8 uses the same hardware for attention.
- **Memory stalls.** With the same B8 binaries, [X9 non-blocking prefetch](docs/EXT_PREFETCH.md) reduces estimated cycles to **744.3 M** (21.26× vs B0, only 0.7% fewer than B8). D-cache misses fall 34%, but stall cycles fall just 4%.
- **Issue width.** [X10 limited dual issue](docs/EXT_DUAL_ISSUE.md) saves 200 cycles on 200 independent pairs. At `-O2` the aligned GEMM binary takes 3,998 cycles on X7 and 3,354 on X10. Pairing saves 644 cycles, but preparing the pairs costs 799 versus the stock 3,199-cycle tile. No X10 whole-model result is claimed.
- **Hardware cost.** Hierarchical synthesis with both caches and 528 SAED32 SRAM macros estimates 437.2 MHz for the base, 407.7 MHz for X7, 418.8 MHz for X9 and 359.3 MHz for X10. X7 adds 1.57% total cell area (17.25% excluding macros). X9 adds 0.24% over X7; its clock difference is on the fetch path, not the prefetcher. The separate flattened and retimed X7 meets the 550 MHz setup target.

**Cost and limits.** Using hierarchical clock estimates and total cell areas gives a projected **19.38× performance per area** for B8/X7 relative to B0. B0 ran on X4-capable RTL without custom instructions; the projection uses the [separately synthesized cached base core](docs/SYNTH_CACHE_CAMPAIGN.md) as its clock and area proxy. X9 and X10 are alternatives, not a combined design. X9's miss reduction is not a direct measure of prefetch accuracy, coverage or extra traffic. X10 throughput is inferred from loop counts and cycles, not hardware issue or stall counters.

## Check the results

**Replay the archived evidence** from the repository root with Python 3.8+ alone. This reads saved results; it does not run a simulator or require EDA licenses.

```bash
python3 -B tools/analysis/check_submission.py
```

Expect `PASS: archived evidence checks only; no new simulation or sign-off.` The checker validates 10 Spike profiles, 22 RTL segments, X10 controls and cached synthesis evidence. It does not check every printed value against the paper. For the kernel result, compare the [recorded phase timings](results/rtl/stage5.md) with the [test program](src/rtl_tests/stage5_fc.c): add GEMM and requantization cycles for each build. For a breakdown of the last two model estimates:

```bash
python3 tools/analysis/block_estimate.py \
  B8=results/rtl/block/xacc_blk_b8.log,results/rtl/block/xacc_head_b8.log \
  X9=results/rtl/block/dstream_blk_b8_x9nb.log,results/rtl/block/dstream_head_b8_x9nb.log
```

**Run a fresh benchmark.** The quantized model is included, but the original benchmark image and ImageNet pixels are not. Follow [model conversion](docs/REPRODUCE.md#model-conversion), [deterministic gray input generation](docs/REPRODUCE.md#embed-a-test-input-and-golden-outputs) and [Spike simulation](docs/REPRODUCE.md#spike-and-the-custom-isa). With the documented tools, a clean checkout produced 523,670,479 B8 instructions and class 78 with zero mismatches. The original image produced 521,223,023 and class 960. Compare each run with its own golden outputs; the instruction count depends on the input.

**Rerun hardware experiments.** [VCS](docs/REPRODUCE.md#cv-wally-and-vcs) requires the external CV-Wally fork and simulator license. [Design Compiler](scripts/synth/README.md) requires licensed tools and SAED32 libraries. Use the pinned revisions and memory configurations for the comparison you want to reproduce.

## Which scripts do I run?

1. **Model generation, no simulation:** [export a checkpoint](docs/REPRODUCE.md#optional-checkpoint-export) only if replacing the supplied model. [Generate static C](docs/REPRODUCE.md#model-conversion) with `tools/tflite2c/gen_model.py`. `dump_ref_tensors.py` creates the golden data on the host.
2. **Verification on the host:** [compare generated C with LiteRT](docs/REPRODUCE.md#host-verification) using `scripts/run/gen_check.sh`. This does not invoke Spike or VCS.
3. **ISA simulation:** [install the extension and run Spike](docs/REPRODUCE.md#spike-and-the-custom-isa). `scripts/build/build_model.sh` only builds; `scripts/run/run_model.sh` generates, builds **and** simulates.
4. **RTL simulation:** [build the test programs](docs/REPRODUCE.md#build-in-core-tests-and-model-segments) using `scripts/rtl/`. The block builder also runs Spike. Launch [VCS on the fork](docs/REPRODUCE.md#cv-wally-and-vcs) for actual cycles. `scripts/ws/` is optional workstation automation.
5. **Synthesis, no inference:** [prepare and run Design Compiler](scripts/synth/README.md) with `scripts/synth/cache.sh` for area and timing. [Replay saved logs](docs/REPRODUCE.md#saved-logs) with `tools/analysis/` without any EDA license.

## Submission guide

1. **Bare-metal workload:** [integer kernels and driver](src/gen/), [startup and linker scripts](src/startup/), [build configurations](scripts/build/build_model.sh).
2. **Model and conversion:** [W8A8 pilot](models/deit_tiny_patch16_224/deit_tiny_w8a8_pilot.tflite), [checkpoint and license](models/deit_tiny_patch16_224/), [export](tools/model/export_deit_w8a8.py), [TFLite-to-C generator](tools/tflite2c/) and [generator notes](docs/GENERATOR.md).
3. **Custom ISA:** [design and encoding](DESIGN.md), [Spike implementation](src/spike_ext/xqmac8_spike.cc), [C oracles](src/kernels/). `xqmac8` writes a dot product, not a running sum; [X7](docs/EXT_XACC.md) adds `xqmacc` and read-and-clear `xqmrd`. [`ldpi`](docs/EXT_POSTINC.md) updates the pointer before loading.
4. **CV-Wally:** [external RTL fork](https://github.com/RachelYangZY/cvw) with [pinned revisions and build commands](docs/REPRODUCE.md#cv-wally-and-vcs); [local patches](rtl/patches/) cover earlier stages through X4.
5. **Verification:** [host tests](tests/), [ISA](results/isa_verify.log) and [load](results/ldpi_verify.log) checks, [RTL testbenches](rtl/tb/), [in-core tests](src/rtl_tests/). On the [1,000-image validation subset](results/accuracy.md), B0/B1 host logits match INT8 LiteRT exactly; top-1 is 65.7% vs 70.7% for FP32.
6. **Benchmarks:** [Spike and host runners](scripts/run/), [RTL builders](scripts/rtl/) and [analysis scripts](tools/analysis/).
7. **Measurements:** [instruction mix, code size and utilization](results/model/instr_mix.md), [operator profiles](results/model/profile.md), [FC tile cycles per stage](results/rtl/stage5.md), [realistic-memory logs](results/rtl/block/) and [DC reports](results/rtl/synth/).
8. **Design space:** [optimization sequence and stall analysis](docs/REALISTIC_MEMORY.md), [prefetch](docs/EXT_PREFETCH.md), [dual issue](docs/EXT_DUAL_ISSUE.md) and [synthesis campaign](docs/SYNTH_CACHE_CAMPAIGN.md).
9. **Presentation:** [final slides](docs/report/slides.pdf) · [Beamer source](docs/report/slides.tex) · [midterm slides](docs/presentation/Midterm%20Presentation%20for%20CompArch.pdf).
10. **Report:** [paper](docs/report/main.pdf) · [source](docs/report/main.tex) · [AI usage](AI_USAGE.md).

### Earlier work

[Experiment notebook](EXPERIMENTS.md) · [pre-optimization profiles](results/model_pre_ew/) · [model summary](docs/MODEL_SUMMARY.md) · [project flow](docs/flow/project_flow.html) · [figures](docs/figures/). Early tile baselines, ideal-memory tests and older ISA snapshots use different builds or assumptions; use the logs above for the final comparisons.
