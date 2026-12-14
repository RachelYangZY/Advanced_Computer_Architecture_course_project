#!/usr/bin/env python3
"""Stage 6: whole-model cycle ESTIMATE from Spike instruction counts and RTL cycles-per-instruction.

Inputs
  results/model/profile.md   per-op-kind retired instructions of the whole model on Spike (the "By op kind" table)
  CPI constants below        measured in CV-Wally RTL on one DeiT FC1 tile (results/rtl/stage4.md, stage5.md)

Method
  cycles = (instructions of FULLY_CONNECTED + BATCH_MATMUL + CONV_2D) * CPI_gemm[config]
         + (instructions of every other op kind)                       * CPI_other
  CPI_gemm: the tile measurement, which includes the requantization step (B1 1.041, X1MAC 1.082, X1 1.115; B0 1.285).
  CPI_other: NOT measured (softmax, layer norm, GELU, add, ...). It is identical for all configs (same code), so it is
  given as a range: 1.00 (no stalls) to 1.285 (the worst CPI measured, the B0 reference loop).
Nothing here is a simulation of the model. Run: python tools/analysis/stage6_estimate.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ["B0", "B1", "B1EW", "X1MAC", "X1", "B2"]  # B2 = X1 plus the software elementwise fix; B1EW = B1 plus it (side measurement)
GEMM_KINDS = {"FULLY_CONNECTED", "BATCH_MATMUL", "CONV_2D"}

# RTL tile measurements (cycles / instret)
CPI_GEMM = {
    "B0": 111331 / 86610,      # stage 4, reference loop (GEMM only, no requantization)
    "B1": 49192 / 47236,       # stage 5 total (GEMM + requantization)
    "X1MAC": 8098 / 7486,
    "X1": 6718 / 6027,
}
CPI_GEMM["B1EW"] = CPI_GEMM["B1"]
CPI_GEMM["B2"] = CPI_GEMM["X1"]  # same hardware and GEMM loop as X1
CPI_OTHER = {"low": 1.0, "high": 111331 / 86610}


def parse_by_op_kind(path):
    """Return {kind: {config: instructions}} from the 'By op kind' table of profile.md."""
    lines = path.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("## By op kind"))
    header = None
    out = {}
    for ln in lines[start + 1:]:
        if ln.startswith("## "):
            break
        if not ln.startswith("|") or set(ln) <= set("|- "):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells[0] == "op kind":
            header = cells
            continue
        row = dict(zip(header, cells))
        num = lambda s: int(s.replace(",", ""))
        out[cells[0]] = {c: num(row[f"{c} instr"]) for c in CONFIGS}
    return out


def main():
    kinds = parse_by_op_kind(ROOT / "results" / "model" / "profile.md")
    gemm = {c: sum(v[c] for k, v in kinds.items() if k in GEMM_KINDS) for c in CONFIGS}
    other = {c: sum(v[c] for k, v in kinds.items() if k not in GEMM_KINDS) for c in CONFIGS}
    total = {c: gemm[c] + other[c] for c in CONFIGS}

    print("| config | GEMM-kind instr (M) | other instr (M) | total instr (M) | CPI_gemm |")
    print("|---|---|---|---|---|")
    for c in CONFIGS:
        print(f"| {c} | {gemm[c]/1e6:,.0f} | {other[c]/1e6:,.0f} | {total[c]/1e6:,.0f} | {CPI_GEMM[c]:.3f} |")
    print()

    cyc = {s: {c: gemm[c] * CPI_GEMM[c] + other[c] * CPI_OTHER[s] for c in CONFIGS} for s in CPI_OTHER}
    print("| config | cycles, other CPI = 1.00 (M) | cycles, other CPI = 1.285 (M) |")
    print("|---|---|---|")
    for c in CONFIGS:
        print(f"| {c} | {cyc['low'][c]/1e6:,.0f} | {cyc['high'][c]/1e6:,.0f} |")
    print()

    print("| comparison | instruction ratio | cycle speedup (other CPI 1.00) | cycle speedup (other CPI 1.285) |")
    print("|---|---|---|---|")
    for a, b in [("B1", "X1"), ("B1", "X1MAC"), ("X1MAC", "X1"), ("B0", "B1"), ("B0", "X1"), ("B1", "B1EW"), ("X1", "B2"), ("B1EW", "B2"), ("B0", "B2")]:
        print(f"| {a} -> {b} | {total[a]/total[b]:.2f}x | {cyc['low'][a]/cyc['low'][b]:.2f}x | {cyc['high'][a]/cyc['high'][b]:.2f}x |")
    print()

    # Amdahl view: what is left once the GEMM kernels are accelerated
    for c in ("B1", "B1EW", "X1", "B2"):
        print(f"{c}: non-GEMM share of instructions {100*other[c]/total[c]:.1f}%, "
              f"of cycles {100*other[c]*CPI_OTHER['low']/cyc['low'][c]:.1f}% to {100*other[c]*CPI_OTHER['high']/cyc['high'][c]:.1f}%")
    # speedup if the non-GEMM ops were free (upper bound for GEMM-only acceleration)
    print(f"X1 over B1 if non-GEMM cost nothing: {gemm['B1']*CPI_GEMM['B1']/(gemm['X1']*CPI_GEMM['X1']):.1f}x")


if __name__ == "__main__":
    sys.exit(main())
