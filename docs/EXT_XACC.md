# Extension X7: internal accumulators (`xqmacc`, `xqmrd`)

Status: Spike model, software, RTL, directed RTL test and whole-model RTL estimate done; all bit-exact.
Measurements and the bottleneck that motivated it: `docs/REALISTIC_MEMORY.md` section 3.8.

## Why
After B6, 58.5% of all instructions are one loop, the 2-row x 4-channel `xqmac8` GEMM loop:
6 `ldpi` + 8 `xqmac8` + 8 accumulating `add` + 2 loop instructions per 64 MACs. A third of the loop is the
`add`s, because `xqmac8` writes a fresh dot product into a register and the running sum lives in another register.
The tile cannot grow to reuse each loaded word more often: 8 sums, 8 dot products, 6 stream pointers, the loaded
words and the loop counter and bound already fill almost all general registers.

Accumulators inside the unit remove both limits: the `add` disappears into the instruction, and 16 sums need no
general registers, so a 4-row x 4-channel tile fits (each loaded word is used 4 times instead of 2-4).

## Instructions
Both use opcode custom-0 (`0x0b`), R-type, `funct7 = 0x2b`, like `xqmac8` (`funct3 = 0`) and `xrequant` (`funct3 = 1`).

```
xqmacc a, rs1, rs2    funct3 = 2, a = rd field (0..15)    acc[a] += sum_{i=0..7} int8(rs1[8i+7:8i]) * int8(rs2[8i+7:8i])
                                                          (32-bit wrap-around; no register is written)
xqmrd  rd, a          funct3 = 3, a = rs1 field (0..15),  rd = sext64(acc[a]); acc[a] = 0
                      rs2 = x0
```

- Sixteen 32-bit accumulators, reset to 0. A sum of K int8 products needs at most 14 + log2(K) bits, so 32 bits are
  enough for every layer (K <= 768).
- `xqmrd` reads and clears in one instruction, so the next output starts from zero without a separate clear.
- An accumulator number of 16..31 is an illegal instruction (Spike traps; the RTL decoder does not match it).
- The accumulators are not saved on a context switch (bare-metal use only).

Example, 4 rows x 4 channels (`src/gen/gemm_core.h`, `gemm_nt_4rows`):

```
loop:   ldpi  v0, 8(pa0) ; ldpi v1, 8(pa1) ; ldpi v2, 8(pa2) ; ldpi v3, 8(pa3)    # 4 activation rows
        ldpi  u0, 8(pw0) ; ldpi u1, 8(pw1) ; ldpi u2, 8(pw2) ; ldpi u3, 8(pw3)    # 4 weight rows
        xqmacc 0, v0, u0 ; xqmacc 1, v0, u1 ; ... ; xqmacc 15, v3, u3            # 16 x 8 = 128 MACs
        addiw i, i, 1 ; blt i, kw, loop
        xqmrd t0, 0 ; sw t0, 0(a0) ; ...                                           # 16 results per 4 x 4 tile
```

26 instructions per 128 MACs (0.20 per MAC), against 24 per 64 MACs (0.38) for the `xqmac8` loop.

## Hardware (CV-Wally fork, branch `x7-xacc`)
- Parameter `XACC_SUPPORTED` (`config/shared/parameter-defs.vh`, `src/cvw.sv`, every `config.vh`): 1 in
  `rv64imc_mem` (simulation) and `rv64imc_syn_x7` (synthesis: `rv64imc` without DTIM/IROM, like the X4 synthesis config).
- Decode (`src/ieu/controller.sv`): `xqmacc` uses an ALU-class control word with `RegWrite = 0`, so it takes the
  forwarded operands like `xqmac8` and never writes the register file or creates a hazard on `rd`. `xqmrd` uses
  the `xrequant` control word (`MDU = 1`, `ResultSrc = MDU`), so a dependent instruction waits one cycle through the
  existing `MDUStallD`, exactly like `mul`. `XQMaccE`, `XQMrdE` and the accumulator number
  (`AccIdxE = XQMrdE ? Rs1E[3:0] : RdE[3:0]`) are pipelined into Execute.
- Execute (`src/ieu/datapath.sv`): the existing `xqmac8` unit computes the dot product of the forwarded operands; its
  low 32 bits (`XQDotE`) go to the MDU. No new arithmetic sits on the Execute path.
- Memory (`src/mdu/xacc.sv`, instantiated in `src/mdu/mdu.sv`): `XQDotE` is registered (`DotM`); the accumulator
  file is 16 x 32 flip-flops. The update `acc[AccIdxM] += DotM` (or the clear of `xqmrd`) happens when the
  instruction leaves Memory (`~StallW & ~FlushW`), so a flushed or squashed instruction never changes an accumulator.
  `xqmrd` reads `acc[AccIdxM]` in Memory and the value replaces the MDU result (`MDUResultM`), which the existing
  `MDUResultW` register carries to Writeback.
- Ordering: an `xqmrd` reads in Memory, when every older `xqmacc` has already left Memory and updated the accumulator,
  so back-to-back `xqmacc` / `xqmrd` on the same accumulator need no stall or bypass.

## Software
`src/gen/gemm_core.h` with `-DGEMM_XACC`: `gemm_nt_4rows` (above); macros `XQMACC(a, x, y)` and `XQMRD(a)` with the
accumulator number as a compile-time constant. `src/gen/ops_opt.c`: the tiled FC/CONV loop (`gemm_rows_tiled`) runs
4 rows at a time when the channel tile is a multiple of 4. B8 (`-DBMM_XACC`) also moves BATCH_MATMUL onto the kernel.
Spike model: `src/spike_ext/xqmac8_spike.cc` (`xqmacc`, `xqmrd`, 16 accumulators, disassembly).

## Verification
1. Spike, full model (config X7): all 1,000 logits bit-exact, 589.4 M instructions (B6: 789.1 M).
2. RTL directed test `src/rtl_tests/stage9_xacc.c`, on the `rv64imc_mem` core with `XACC_SUPPORTED = 1`, PASS:
   - all 16 accumulators x 64 interleaved random `xqmacc`, read back, and read again (cleared to 0);
   - 32-bit wrap-around and sign extension (16,700 maximal products);
   - `xqmrd` at distance 1, 2 and 3 after the last `xqmacc`, with its result used by the next instruction;
   - accumulator 5 against register x5 (no false register dependency in either direction);
   - `xqmacc` in the shadow of a taken branch (fetched, then squashed: not accumulated);
   - the 4 x 4 GEMM kernel against a C reference.
   Timing, warm caches: 200 back-to-back `xqmacc` take 203 cycles (1 per instruction).
3. RTL, stem + block 0 and head programs (X7 and B8): `RESULT PASS` (output bytes equal TFLite).
4. Synthesis: see `docs/REALISTIC_MEMORY.md` section 3.8.
