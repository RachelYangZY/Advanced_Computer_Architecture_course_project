# AI-Assisted Work

An LLM coding assistant (Cursor) was used throughout this project. The project owner is responsible for verifying
all technical decisions, measurements and generated code. The report distinguishes measured
results, estimates from simulator logs and projections combining different experiments.

## What the assistant did

- **Model export and pilot quantization.** Repaired the DeiT-Tiny LiteRT/AI Edge Quantizer export flow, verified FP32 parity, and
  audited a one-image W8A8 pilot. The pilot's single-sample accuracy is not a representative validation result;
  see [the separate validation sweep](results/accuracy.md) for task-level accuracy.
- **TFLite-to-C generator** (`tools/tflite2c`, `src/gen/ops_ref.*`): parser, memory planner, operator lowering, host
  verification against the TFLite interpreter, and the investigation of TFLite's rounding behavior (including the three
  empirical choices listed in `docs/GENERATOR.md`).
- **Kernels and ISA**: B1/X1 kernels, the `xrequant` TFLite-exact modes, directed and randomized ISA verification
  (`src/workloads/isa_verify_main.c`).
- **RTL and measurement**: assistance with CV-Wally changes, testbenches, scheduling experiments,
  cache debugging, simulation and synthesis scripting, SRAM wrappers, and interpretation of tool reports.
- **Analysis and documents**: operator profiles, PC histograms, estimator and log checks,
  the report and presentation sources, and the reproduction guide. Failed or mismatched
  configurations are not silently treated as measurements of the intended extensions.

## What the team must verify

- The instruction semantics and encodings in `DESIGN.md` are the team's design decisions; the assistant proposed and implemented them.
- Start with `python3 -B tools/analysis/check_submission.py` for the archived checks. Use
  [the reproduction guide](docs/REPRODUCE.md) for independent runs and their prerequisites.
- The empirical generator choices (RSQRT bias, MEAN rounding rule, integer softmax) reproduce TFLite on the tested inputs only.