# Stage 3: xrequant datapath (multiply-class, Execute/Memory split, in the MDU)

Fork branch `stage3-xrequant` (patch: `rtl/patches/stage3-xrequant.patch`). New unit `src/mdu/xrequant.sv`:
Execute does the shift clamp, the 32-bit-wrapping left shift and the 32x32 signed multiply and registers the
64-bit product plus 15 control bits; Memory adds the nudge, truncates, rounds (half up or half away), adds the
zero point and saturates. The result replaces the mul/div result at Writeback (`XReqM` select in `mdu.sv`), and
the controller gives `xrequant` multiply-class controls so the existing dependent-use stall applies. Generated
only when `XQMAC8_SUPPORTED = 1`.

## Results (rv64imc, VCS)

- Unit testbench `rtl/tb/xrequant_tb.sv`, 35,920 oracle vectors (all four mode values, shifts beyond +-31,
  INT32_MIN corners): `xrequant_tb: 35920 cases, 0 mismatches -> PASS`.
- In-core test `src/rtl_tests/stage3_xrequant.c`:
  ```
  rand_fail=0 dep_fail=0 mix_fail=0
  XR_DEP cycles=400 XR_INDEP cycles=201 XR_ADD cycles=601 (200 xrequant each; XR_ADD has 400 instr)
  PASS
  ```
  Random operands, dependent use at distance 1, 2, 3, and mixing with mul, xqmac8 and itself are all correct.
- Timing: independent xrequant 1 cycle each; a dependent xrequant chain 2 cycles each, and xrequant plus an
  immediately dependent add 3 cycles per pair. This is the same behaviour as mul (MUL_DEP 401, MUL_ADD 603):
  one stall cycle when the next instruction uses the result.
- Regression: `stage2_xqmac8` PASS (XQ_DEP 201, XQ_INDEP 201, XQ_ADD 401, unchanged); `stage1_decode`
  `t1=35 t2=0 traps=2 mcause=2 chk=68` (t2 changed from the sll stub's 640 to the real result: acc 5,
  multiplier 7, shift 0 rounds to 0).

**Stage 3 passes.**
