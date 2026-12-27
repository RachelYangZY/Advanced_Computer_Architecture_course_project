# Quantized DeiT-Tiny on bare-metal RV64IMC

Advanced Computer Architecture · [Report (PDF)](docs/report/main.pdf) · [LaTeX](docs/report/main.tex) · [Final slides](docs/report/slides.pdf) · [Reproduce](docs/REPRODUCE.md) · [Grading checklist](SUBMISSIONS.md) · [Requirements](docs/project-requirements.md)

We run all 648 operators of DeiT-Tiny (5.7 M parameters, 1.254 GMAC per image) with INT8 weights and activations, static buffers and no floating-point or vector hardware. We use **Spike for instruction counts** and **CV-Wally RTL for cycles and stalls**.

## What changed performance?

- **Scalar arithmetic and loads.** Fully connected layers, batched matrix multiplication and convolution account for 93% of baseline instructions. Register blocking (B1) cuts the [full-model count](results/model/profile.md) from 12.71 B to 6.58 B. The eight-lane signed dot product `xqmac8` (X1MAC) brings it to 1.85 B; fixed-point `xrequant` (X1) to 1.70 B. X1 reduces fully connected instructions **7.50× vs B1**.
- **Data movement and accumulation.** Pre-increment loads, optimized non-GEMM kernels, cache tiling and 16 internal accumulators bring B8 to **521.2 M instructions**. On the X7 core, B8 takes an estimated **749.6 M cycles** versus **15,826.9 M** for B0.
- **Memory stalls.** With the same B8 binaries, [X9 non-blocking prefetch](docs/EXT_PREFETCH.md) reduces estimated cycles to **744.3 M** (21.26× vs B0, only 0.7% fewer than B8). D-cache misses fall 34%, but stall cycles fall just 4%.
- **Issue width.** [X10 limited dual issue](docs/EXT_DUAL_ISSUE.md) saves 200 cycles on 200 independent pairs. At `-O2` the aligned GEMM binary takes 3,998 cycles on X7 and 3,354 on X10. Pairing saves 644 cycles, but preparing the pairs costs 799 versus the stock 3,199-cycle tile. No X10 whole-model result is claimed.
- **Hardware cost.** Hierarchical synthesis with both caches and 528 SAED32 SRAM macros estimates 437.2 MHz for the base, 407.7 MHz for X7, 418.8 MHz for X9 and 359.3 MHz for X10. X7 adds 1.57% total cell area (17.25% excluding macros). X9 adds 0.24% over X7; its clock difference is on the fetch path, not the prefetcher. The separate flattened and retimed X7 meets the 550 MHz setup target.

The cycle estimates use [VCS logs](results/rtl/block/) for the stem, one complete transformer block and the head: **stem + 12 × block 0 + head**. They are not full-model RTL runs or wall-clock speedups. [Method and bottlenecks](docs/REALISTIC_MEMORY.md) · [Synthesis scope and limitations](docs/SYNTH_CACHE_CAMPAIGN.md)

## Check the results

From the repository root, with Python 3.8+ alone:

```bash
python3 -B tools/analysis/check_submission.py
```

Expect `PASS` after checking 10 Spike profiles, 22 RTL segments, X10 controls and cached synthesis. For a detailed breakdown of the last two model estimates:

```bash
python3 tools/analysis/block_estimate.py \
  B8=results/rtl/block/xacc_blk_b8.log,results/rtl/block/xacc_head_b8.log \
  X9=results/rtl/block/dstream_blk_b8_x9nb.log,results/rtl/block/dstream_head_b8_x9nb.log
```

The quantized model is included. The original benchmark image, ImageNet pixels, full CV-Wally fork and licensed EDA tools are **not** bundled. For an independent run, use the [deterministic gray input](docs/REPRODUCE.md#embed-a-test-input-and-golden-outputs). A clean checkout produced 523,670,479 B8 instructions and class 78 with zero mismatches. The archived original-image result is 521,223,023 and class 960.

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
