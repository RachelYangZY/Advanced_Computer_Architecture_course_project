# Final submission checklist

The [README](README.md#submission-guide) maps all ten [deliverables](docs/project-requirements.md#8-final-deliverables) to their source files. Start with the [paper](docs/report/main.pdf), [slides](docs/report/slides.pdf) and [reproduction instructions](docs/REPRODUCE.md).

## Evidence by grading criterion

- **Functional correctness:** [arithmetic and load tests](docs/REPRODUCE.md#directed-and-randomized-checks), [RTL units](rtl/tb/), [in-core programs](src/rtl_tests/), [accuracy](results/accuracy.md). Verify the output bytes, not just the top class or simulator exit status.
- **Architecture analysis:** [instruction classes, code footprint and utilization](results/model/instr_mix.md), [all operators](results/model/profile.md), [memory stalls and locality](docs/REALISTIC_MEMORY.md).
- **Design:** [ISA and rounding](DESIGN.md), [custom Spike handlers](src/spike_ext/xqmac8_spike.cc), [CV-Wally revisions](docs/REPRODUCE.md#cv-wally-and-vcs), [synthesis wrappers](scripts/synth/).
- **Quantitative evaluation:** [FC tile](results/rtl/stage5.md) goes from 49,192 cycles (B1) to 8,098 (X1MAC) and 6,718 (X1) on local memory. [Block and head logs](results/rtl/block/) instead use cached RTL. [Hardware costs](docs/SYNTH_CACHE_CAMPAIGN.md) include matched L1 SRAM. [X9](docs/EXT_PREFETCH.md) and [X10](docs/EXT_DUAL_ISSUE.md) are independent experiments.
- **Reproducibility:** `python3 -B tools/analysis/check_submission.py` verifies archived profiles, golden checks, timing and macro reports. Conversion and new simulations have [separate prerequisites](docs/REPRODUCE.md); the original input pixels, ImageNet and licensed libraries are not distributed. See [AI usage](AI_USAGE.md).

The earlier [midterm presentation](docs/presentation/Midterm%20Presentation%20for%20CompArch.pdf) and [experiment notebook](EXPERIMENTS.md) are historical. The final model counts are **12,705,105,822** (B0) and **521,223,023** (B8) instructions on Spike. The **21.11×** B8 cycle speedup is an RTL estimate, not an ISA ratio or measured wall time.
