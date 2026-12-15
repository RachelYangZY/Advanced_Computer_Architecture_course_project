# Extension X3: pointer-update load (`ldpi`)

Status: Spike model, GEMM-loop software and RTL written. Spike and software verified (ISA level). RTL not yet simulated or synthesized (no RTL tools on the development PC; run on ws24, commands in `results/rtl/stage8.md` once run). Motivation and numbers: `results/bottlenecks.md`.

## Why
The optimized GEMM inner loop (31 instructions per 64 MACs) spends 7 instructions on addresses: 6 `add rX, base, index` (one per operand stream) and 1 index update. RV64 loads only have `imm(rs1)` addressing, so a streaming pointer needs a separate add. A load that also updates its pointer folds the add into the load and removes the shared index.

## Instruction
Opcode custom-1 (`0x2b`), I-type, `funct3 = 3`:

```
ldpi rd, imm(rs1)      rs1 = rs1 + sext(imm12)
                       rd  = mem64[rs1]            (the new rs1)
```

- This is **pre-increment**: the load address is the updated pointer. The requirements call the feature "post-increment load/store"; the difference is only where the pointer starts. A post-increment load needs one more adder in Execute (address = old rs1, update = rs1 + imm). Pre-increment reuses the existing ALU address sum as both the load address and the new pointer, so it needs no new adder. In software the three-line difference is that each stream pointer starts one word before its first element.
- Constraints: `rd != rs1` and `rd != x0`. Spike raises an illegal-instruction trap; the hardware result is undefined.
- A trap (misaligned address, access fault) leaves `rs1` unchanged (the pointer write is cancelled with the load by the Writeback flush).
- Only the 64-bit form exists (`funct3 = 3` is the `ld` size field). Other sizes could use other `funct3` values.

Example, summing a stream of 64-bit words with a pointer starting one word before the array:

```
        addi  a0, a0, -8        # a0 = &w[0] - 8, once before the loop
loop:   ldpi  t0, 8(a0)         # a0 += 8; t0 = mem64[a0]  (= w[i])
        add   s0, s0, t0
        bne   ...
```

## Hardware (CV-Wally branch `stage8-ldpi`)
- `config`: parameter `LDPI_SUPPORTED` (1 in `rv64imc`, 0 elsewhere), added like `XQMAC8_SUPPORTED`.
- Decode (`src/ieu/controller.sv`): custom-1 with `funct3 = 3` uses the same control word as `ld`, plus a `LdPi` bit that is pipelined to Writeback together with the pointer register number `Rs1`.
- Execute: no change. `IEUAdrE` (rs1 + imm) is already the load address, and `IFResultW` carries it to Writeback.
- Writeback: the register file gets a second write port (`we4/a4/wd4`, `src/ieu/regfile.sv`). While an `ldpi` is in Writeback, port 3 writes the loaded value to `rd` and port 4 writes `IFResultW` to `rs1`. Port 3 wins if both name the same register.
- Hazards, X3 (as first built): the new pointer was not forwarded. A Decode-stage instruction that reads `rs1` stalled while the `ldpi` was in Execute or Memory (`PtrStallD`). RTL measurement: 200 back-to-back `ldpi` on one pointer took 601 cycles (3 each), worse than `ld` + `addi` (2). The GEMM loop never hit the stall (six different pointers).
- Hazards, X4 (`x4-ldpi-fwd`): `PtrStallD` is removed. The pointer is the load address, so it is forwarded like an ALU result: from Memory (`IFResultM`, select 10) when `Rs1E/Rs2E == Rs1M` with `LdPiM`, and from Writeback (`IFResultW`) when the match is with `LdPiW`; for the Writeback case a 2:1 mux in front of the existing forward input picks `IFResultW` instead of `ResultW` (`PtrFwdAW/BW`). `rd != rs1` guarantees a pointer match and a load-data match never coincide. A chained `ldpi` costs 1 cycle again. Cost: two compare terms in the forwarding logic and two 2:1 muxes on the Writeback forward path (timing to be checked in synthesis).
- No change to the LSU, the hazard unit, or forwarding.

## Software
`gemm_core.h` with `-DGEMM_LDPI`: six `ldpi` replace the six `add` + six `ld` + `addi`; the six stream pointers are initialised one word early (6 extra `addi` per call of the main loop). Inline-asm wrapper in `src/kernels/ldpi.h`.

## Verification
1. Spike: `scripts/run/verify_ldpi.sh` (3 seeds, 100,520 directed and random tests each, 0 failures). Not covered: the trap case (no handler in the test).
2. Full model on Spike (config X3): logits bit-exact, 1,159.4 M instructions (B2: 1,292.7 M).
3. RTL (to run on ws24): `src/rtl_tests/stage8_ldpi.c`: directed immediates, streaming walk, pointer read at distance 1 to 4 (exercises the stall), load-use, a GEMM-style 6-stream loop with `xqmac8`, and timing of `ldpi` against `ld` + `addi`. Then the FC tile `src/rtl_tests/stage5_fc.c` built with `-DGEMM_XQMAC8 -DUSE_XREQUANT -DGEMM_LDPI`.
4. Synthesis: area and Fmax at the Stage 7 targets (the second write port is the area and timing risk).

## Results to report
Instructions and cycles per GEMM-loop iteration, FC tile cycles in RTL, whole-model estimate, area (um2 and %), Fmax, speedup/area, accuracy (bit-exact).
