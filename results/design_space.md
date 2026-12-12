# Design-space log

One row per option tried or considered. "Final" = included in the final model. Every row points to the file holding its numbers. Add a row (including rejected options) whenever something is measured.

| ID | Option | Level measured | Speedup | Area / cost | Accuracy | Decision | Evidence |
|---|---|---|---|---|---|---|---|
| S1 | Software optimization (B0 -> B1) | Spike, RTL tile | tile 111,331 -> 46,456 cyc | none | identical logits (1000 imgs) | Final | results/rtl/stage4.md, results/accuracy.md |
| H1 | xqmac8 (X1MAC) | Spike, RTL tile, synth | tile 8.67x vs B1; model est. 3.25-3.55x | +3.3% (4,785 um2, hierarchical) | identical logits | Final | stage2/4/6/7.md |
| H2 | xrequant (X1) on top of xqmac8 | RTL FC tile, synth | tile 1.21x over X1MAC; model est. 1.07-1.08x | +11.1% (17,158 um2) | identical logits | TBD (see note) | stage3/5/6/7.md |
| H3 | Post-increment load/store | - | - | - | - | planned | - |
| H4 | Hardware loops | - | - | - | - | planned | - |
| H5 | W8A16 | - | - | - | - | optional | - |

Note on H2: speedup per area of xrequant alone is about 0.96-0.97 at model level (estimate). Either keep it as the fastest configuration or replace it with a smaller design (H2b); the final choice is made once the 550/650 MHz synthesis results are in.

Rejected / not applicable (record the reason):
- Caches (pipelined, banked, non-blocking, prefetch): our rv64imc configuration has no caches (IROM/DTIM), so these need a different base configuration.
