# Stage 2: xqmac8 datapath (Option 1, ALU-class, single cycle in Execute)

Fork branch `stage2-xqmac8` (patch: `rtl/patches/stage2-xqmac8.patch`). New unit `src/ieu/xqmac8.sv`
(eight signed int8 multipliers and an adder tree, combinational), selected in the Execute-stage result
mux by one new control bit (`XQMac8E`, Execute control register 45 to 46 bits). Generated only when
`XQMAC8_SUPPORTED = 1`.

## In-core test (rv64imc, VCS), `src/rtl_tests/stage2_xqmac8.c`

```
rand_fail=0 dep_fail=0 chain_fail=0
XQ_DEP cycles=201 XQ_INDEP cycles=201 XQ_ADD cycles=401 (200 xqmac8 each; XQ_ADD has 400 instr)
PASS
```

- 2000 random operand pairs match the C oracle `xqmac8_reference`; dependent adds at distance 1, 2, 3
  and xqmac8 to xqmac8 chains (result as source A and as source B) are correct, so forwarding from M and W works.
- Timing: 200 dependent xqmac8 take 201 cycles, 200 independent take 201, and 200 xqmac8 each followed by
  a dependent add take 401 (the last cycle is the counter read). So xqmac8 is **1 cycle per instruction,
  with no stall even when the next instruction uses its result**, the same as a plain `add`.
  (A dependent `mul` costs 2 cycles and a dependent use of a `mul` result costs one stall.)

## Status
- Unit testbench `rtl/tb/xqmac8_tb.sv` with ~22,000 oracle vectors: run on the server, result to be recorded.
- Regression (hello, count_test, mul_latency, stage1_decode on rv64imc and rv64gc): to be recorded.
- Fmax effect of the multiplier tree in the Execute stage is unknown until synthesis (Stage 7). Fallback is
  the mul-like E/M split (Option 2).
