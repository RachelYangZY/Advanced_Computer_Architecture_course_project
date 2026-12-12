# Stage 7: synthesis (Design Compiler, SAED32 RVT, topographical mode, ws24)

Runs of `wallypipelinedcore` through the course flow (`synthDC`, `synth.tcl`), same sources (fork branch `stage7-synth`, built on
`stage3-xrequant`), same settings for each pair, only `XQMAC8_SUPPORTED` differs:
`make synth DESIGN=wallypipelinedcore CONFIG=<cfg> TECH=saed32psyn FREQ=<MHz> USESRAM=0 MAXOPT=<0|1> AUTOUNGROUP=0 SAIFPOWER=0`
- `rv64imc_syn_base`: XQMAC8_SUPPORTED = 0.   `rv64imc_syn_xq`: XQMAC8_SUPPORTED = 1.
- Both configs are `config/rv64imc` with `IROM_SUPPORTED = 0`, `DTIM_SUPPORTED = 0`, `EXT_MEM_SUPPORTED = 1` (core on the AHB bus; no memory
  is synthesized, no caches, no SRAM macros). Derived with
  `sed -e 's/\(IROM_SUPPORTED *= *\)1/\10/' -e 's/\(DTIM_SUPPORTED *= *\)1/\10/' -e 's/\(EXT_MEM_SUPPORTED *= *\)0/\11/'`, and for the base also
  `-e 's/\(XQMAC8_SUPPORTED *= *\)1/\10/'`.
- First attempt (Nov 29) gave a meaningless 183.7 um^2 design (no sequential cells): with `EXT_MEM_SUPPORTED = 0` and IROM/DTIM off no address
  region exists (`src/mmu/adrdecs.sv`), the core can never fetch, and synthesis removed all logic. Those results are discarded.
- Area is "Total cell area" (standard-cell area before place and route); "Total area" is reported undefined (no wire-load model).

## Flattened runs (MAXOPT=1: flatten, boundary optimization, retiming)
| Target | base area (um^2) | base slack (ns) | xq area (um^2) | xq slack (ns) | area ratio xq / base |
|---|---|---|---|---|---|
| 500 MHz (2.000 ns) | 135,825 | +0.000045 (met) | 165,737 | +0.000038 (met) | 1.220 |
| 600 MHz (1.667 ns) | 142,004 | -0.079 | 164,257 | -0.010 | 1.157 |
| 1000 MHz (1.000 ns) | 143,473 | -0.484 | 169,652 | -0.670 | 1.182 |

Sequential cells at 1000 MHz: base 5,093, xq 5,733.

Reading:
- Both cores meet 500 MHz. At 600 MHz neither meets timing: base is 0.079 ns short (achievable about 573 MHz), xq 0.010 ns short (about 596 MHz).
  The two cores therefore reach about the same clock, roughly 570 to 600 MHz. The earlier estimate from the 1000 MHz runs (base 674 MHz, xq 599 MHz,
  ratio 0.89) is not reliable: at a target this far out the tool gives up at different points. The xq core is NOT shown to be slower.
- Area cost of the two instructions: +16% to +22% depending on the target (+30,000 um^2 at the met 500 MHz point, +22.0%). The area of the same core
  varies by a few percent between targets (xq: 165,737 at 500 MHz, 164,257 at 600 MHz), which is tool noise; quote a range.

## Hierarchical runs (MAXOPT=0, 600 MHz, 2026-12-12 11:06; assumed from the run dates, to be confirmed)
| | base | xq |
|---|---|---|
| Total cell area (um^2) | 143,742 | 164,954 |
| Reported slack (ns) | -36.26 | -36.85 |

The slack of about -36 ns in both is not a real timing result (the script warns that reporting below the wrapper level needs the clock recreated);
do not use it. The area difference, +21,212 um^2 (+14.8%), is for the per-unit breakdown only (to do: per-module areas from `area.rep`).

### Per-unit area (hierarchical xq run, 600 MHz, `area.rep`)
| Unit | Cell area (um^2) | Share of the xq core |
|---|---|---|
| `xqmac8` unit (`ieu/dp/xqmac8gen.xqmac8unit`) | 4,294.5 | 2.6% |
| `xqmac8` result mux (`xqmac8gen.xqmac8mux`) | 490.5 | 0.3% |
| `xrequant` (`mdu.mdu/xreq.xrequant`, includes its pipeline registers) | 17,158.3 | 10.4% |
| Sum of the new units | 21,943 | 13.3% |
The hierarchical difference xq - base is 21,212 um^2, consistent with the sum (about 3% apart). `xrequant` is about 78% of the added area; its registers
(`prodReg` 64 bits and small control registers) are under 1,000 um^2, so the 32x32 multiplier and rounding logic are the bulk.
Estimate of value (Stage 6 cycle gains, areas from this run, no clock effect): X1MAC over B1 about 3.25x to 3.55x for +3.3% area;
X1 over X1MAC about 1.07x to 1.08x (whole model) for +11.1% area, i.e. speedup per area slightly below 1.

## Derived: performance and speedup per area (estimates)
Time per image = cycles / clock. Fmax ratio xq / base is between 0.89 (pessimistic, from the 1000 MHz runs) and 1.04 (from the 600 MHz runs);
area ratio between 1.16 and 1.22.
| Quantity | Cycle speedup (RTL / Stage 6) | Time speedup (Fmax ratio 0.89 to 1.04) | Time speedup per area (pessimistic to optimistic) |
|---|---|---|---|
| FC1 tile with requant, B1 -> X1 (Stage 5) | 7.32x | 6.5x to 7.6x | 5.3x to 6.6x |
| Whole model, B1 -> X1 (Stage 6 estimate) | 3.46x to 3.82x | 3.1x to 4.0x | 2.5x to 3.4x |
Pessimistic = Fmax ratio 0.89 and area ratio 1.22 with the lower cycle speedup; optimistic = Fmax ratio 1.04, area ratio 1.157 and the higher cycle speedup.

## Limits (state in the report)
- Fmax is not measured to the point where timing is met and then fails; it is extrapolated from the slack at 600 MHz. Runs at 550 and 650 MHz
  would pin it down.
- Where the critical path lies was not identified (flattened and retimed names). The per-unit breakdown needs the MAXOPT=0 reports.
- Core only: no instruction or data memory, no caches. Area is before place and route.
