# Paper and final presentation

- [Eight-page IEEE conference paper](main.pdf) · [LaTeX](main.tex)
- [Final presentation](slides.pdf) · [Beamer source](slides.tex)

Each `.tex` is self-contained: figures are drawn with TikZ and the reference list is inline. For Overleaf upload the desired source, select it as the main document and use pdfLaTeX. For a local build on Ubuntu:

```bash
sudo apt-get install latexmk texlive-latex-recommended texlive-publishers texlive-pictures texlive-fonts-recommended
cd docs/report
latexmk -pdf -halt-on-error main.tex slides.tex
```

Alternatively run `pdflatex -halt-on-error` twice on each file. The documents use a course byline; personalize it for a named submission.

## Data behind the paper

Run `python3 -B tools/analysis/check_submission.py` from the repository root. See [reproduction instructions](../REPRODUCE.md) for fresh builds and simulations.

- **Profiling and implementation:** [Spike PC histogram](../../results/model/instr_mix.md), [operator counts](../../results/model/profile.md), [instruction definitions](../../DESIGN.md), [accumulator datapath](../EXT_XACC.md).
- **Verification:** [ISA checks](../../results/isa_verify.log), [load checks](../../results/ldpi_verify.log), [unit and in-core RTL](../../results/rtl/), [validation subset](../../results/accuracy.md).
- **Performance:** [FC tile](../../results/rtl/stage5.md), [cached segments](../../results/rtl/block/), [tile sweep and stalls](../REALISTIC_MEMORY.md), [prefetch controls](../EXT_PREFETCH.md), [issue controls](../EXT_DUAL_ISSUE.md).
- **Synthesis:** [flow and exclusions](../SYNTH_CACHE_CAMPAIGN.md), [raw DC reports](../../results/rtl/synth/campaign/). Timing projections use the measured cycle estimates and the hierarchical frequency estimates; they are not post-layout measurements.
