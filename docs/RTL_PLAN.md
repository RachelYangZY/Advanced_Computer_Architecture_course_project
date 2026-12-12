# CV-Wally RTL Plan: small, testable steps

Goal: implement `xqmac8` and `xrequant` in CV-Wally and measure cycles, CPI, Fmax and area, without ever
having to simulate the whole model in RTL (about 1.7 G instructions per image in X1, far too slow).

Rules for every stage:
- One change at a time, on its own git branch. Each stage ends with a pass/fail test, and every earlier test is re-run.
- Test the new logic in a small unit testbench first (fast), then in the core (slower), then on a program.
- Test vectors always come from the existing C oracles (`src/kernels/xqmac8.c`, `src/kernels/xrequant_ref.h`), so RTL,
  Spike and the oracle are checked against the same thing.
- Record every number (simulation speed, cycles, CPI) in `results/rtl/` as you go.

Both instructions have two sources and a write-only `rd`, so no register-file change is needed.

## Stage 0: get a baseline running (no custom instructions yet)
- Build CV-Wally configured as RV64IMC (no F/D) and run a trivial bare-metal program.
- Run the existing smoke-style programs unchanged and record **simulation speed** (instructions or cycles per second).
- Pass: the program prints or exits correctly, and the cycle count is repeatable.
- Why first: simulation speed decides how large a workload every later stage can use.
- Unknown until checked: simulator (Verilator, Questa, ...), how a program is loaded, how to read `mcycle`/`minstret`.

## Stage 1: decode only
- Add the custom-0 opcode (`0x0b`, funct3 0 = `xqmac8`, funct3 1 = `xrequant`, funct7 `0x2b`) to the decoder.
- Stub the result (for example `rd = rs1`) so only decode, operand read and write-back are tested.
- Pass: a small assembly test sees `rd` written, the pipeline doesn't hang, other instructions are unaffected,
  and an unknown funct3 still traps.
- Reuse the encoding checks in `tests/test_xqmac8_encoding.c` and `tests/test_xrequant_encoding.c`.

## Stage 2: `xqmac8` datapath (unit testbench first)
- Write the 8-lane signed 8x8 multiplier array and adder tree as a standalone module.
- Generate vectors from `xqmac8_reference` into a file: the directed patterns plus random pairs, with expected sums.
- Pass: 0 mismatches in the unit testbench.
- Then connect it to the core and run `tests/xqmac8_smoke.S` (expects `a0 == 16`).
- Decision to record: single-cycle or multi-cycle execution. This sets the latency of the instruction and
  affects Fmax.

## Stage 3: `xrequant` datapath (unit testbench first)
- Write the 32x32 signed multiply, rounding nudge, shift, zero-point add and int8 saturation as a standalone module,
  including modes 0, 1 and 2 and the left-shift case.
- Vectors from `xrequant_reference`: the edge-case grid from `isa_verify_main.c` (about 90 K) plus random cases.
- Pass: 0 mismatches. Also reproduce the illegal cases (mode 3, shift outside -31..31).
- Then integrate and run the xrequant part of `isa_verify_main.c` in RTL.
- Decision to record: multi-cycle multiply, and how the pipeline stalls for it.

## Stage 4: one GEMM tile (first cycle numbers)
- Use the tile tools already in the repo (`tools/extract/extract_deit_gemm_tile.py`, `src/workloads/deit_*`).
  First check that the tile builds with the new two-source instruction format; I have not built these
  workloads since that change.
- Run B1 and X1 on the same tile in RTL. Compare outputs with the golden result.
- Record cycles, CPI and the cycle speedup. Compare the instruction ratio with Spike's, to see how far
  cycles differ from instruction counts.
- Pass: output matches golden, and the numbers are written to `results/rtl/`.
- This is the minimum RTL evaluation the requirements ask for ("at least one representative kernel").

## Stage 5: one operator with requantization
- Run one full FC op (for example the block 0 `fc1`) in B1 and X1, with `xrequant` in the loop.
- Pass: output bit-exact against the Spike result. Record cycles per MAC for the kernel and for the requantization.

## Stage 6: model-level estimate (do not simulate the whole model)
- Spike gives instruction counts per op for the whole model. Stages 4 and 5 give measured cycles per instruction type.
- Combine them into a whole-model cycle estimate, and label it as an estimate.
- If Stage 0 shows the simulator is fast enough, run one transformer block in RTL (about 137 M instructions in X1)
  to check the estimate. Otherwise skip it.

## Stage 7: synthesis (area and Fmax)
- Synthesize baseline CV-Wally and the version with both instructions, with Synopsys DC or RTL Architect on the SAED 32/28 nm library.
- Record area, critical path and Fmax for both. Report speedup per area, the metric the requirements recommend.
- Unknown: tool and library access. Confirm early (see `OPEN_ISSUES`).

## What to produce along the way
| Item | From |
|---|---|
| Cycle count, CPI, speedup | Stages 4 and 5 |
| Fmax / critical path, area | Stage 7 |
| RTL verification evidence | Stages 2 and 3 (unit tests), 4 and 5 (programs) |
| Speedup / area | Stages 4 to 7 combined |

## Open items to settle first
1. Is the CV-Wally repository cloned, and does it build in your environment?
2. Which simulator, and how fast is it (Stage 0)?
3. Is the multiplier single-cycle in the target clock, or must the instructions be multi-cycle?
4. Access to Synopsys tools and the SAED libraries (lab or school server?).
5. Due dates for the final report and presentation are not in the handout.

## Things already done that this plan reuses
- Instruction semantics and oracles: `src/kernels/xqmac8.c`, `src/kernels/xrequant_ref.h`.
- Directed and random test generator: `src/workloads/isa_verify_main.c`.
- Encodings: `src/kernels/xqmac8_encoding.h`, `src/kernels/xrequant_encoding.h`.
- Spike results for comparison: `results/model/profile.md`, `results/model/instr_mix.md`.
