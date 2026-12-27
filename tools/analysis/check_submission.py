#!/usr/bin/env python3
"""Read-only replay of the submitted Spike, VCS and DC evidence (Python 3.8+)."""
from pathlib import Path
import re
import sys

from block_estimate import estimate, read, total

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
RTL = RESULTS / "rtl"
DC = RTL / "synth" / "campaign"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts" / "synth"))
from campaign import check_area


def require(condition, path, reason):
    if not condition:
        raise ValueError(f"{path.name}: {reason}")


def capture(path, pattern):
    matches = re.findall(pattern, path.read_text(errors="replace"), re.M)
    require(len(matches) == 1, path, f"expected one match for {pattern}")
    return matches[0]


def profile(path, indices, boundary, rtl=False):
    text = path.read_text(errors="replace")
    ids = [int(i) for i in re.findall(r"^PROF op=(\d+)", text, re.M)]
    require(ids == list(indices), path, "missing, duplicated or unordered operators")
    capture(path, rf"^CHECK {boundary} mismatches=0 max_diff=0 top1=(\d+) golden_top1=\1$")
    capture(path, r"^RESULT PASS$")
    capture(path, r"^SUCCESS! All tests ran without failures\." if rtl else r"^exit=0$")
    ops = read([path])
    counts = capture(path, r"^TOTAL instret=(\d+) cycles=(\d+)$")
    for key, reported in zip(("instret", "cycles"), counts):
        require(total(ops, indices, key) == int(reported), path, f"{key} sum != TOTAL")
    if rtl:
        require(all({"dcs", "dcm", "dca"} <= fields.keys() for _, fields in ops.values()),
                path, "missing D-cache counters")
    return ops


def full_model():
    print("Spike: all 648 operators, instructions (not hardware cycles)")
    for name in "B0 B1 X1MAC X1 B2 X3 B5 B6 X7 B8".split():
        path = RESULTS / "model" / f"{name}.log"
        ops = profile(path, range(648), "t776 n=1000")
        n = total(ops, range(648), "instret")
        require(total(ops, range(648), "macs") == 1253683200, path, "unexpected workload")
        if name == "B0":
            base = n
        error = estimate(ops)[0]["instret"] / n - 1
        print(f"{name:6} {n:14,}  vs B0 {base/n:5.2f}x  block estimator error {error:+.3%}")


def cached():
    pairs = {c.upper(): f"mem_{{}}_{c}" for c in "b0 b1 x1 b2 x3 b5 b6".split()}
    pairs.update(X7="xacc_{}_x7", B8="xacc_{}_b8",
                 X9blocking="dstream_{}_b8_blk", X9="dstream_{}_b8_x9nb")
    print("VCS: estimated cycles = stem + 12 x block 0 + independent head")
    cycles = {}
    for name, template in pairs.items():
        blk, head = (RTL / "block" / (template.format(k) + ".log") for k in ("blk", "head"))
        ops = profile(blk, range(60), "t188 n=37824", rtl=True)
        ops.update(profile(head, range(632, 648), "t776 n=1000", rtl=True))
        events = estimate(ops)[0]
        c = cycles[name] = events["cycles"]
        print(f"{name:10} {c:14,}  vs B0 {cycles['B0']/c:5.2f}x  CPI {c/events['instret']:.3f}"
              f"  D misses {events['dcm']:,} ({events['dcm']/events['dca']:.2%} of accesses)"
              f"  stalls {events['dcs']:,} ({events['dcs']/c:.1%} of cycles)")
    return cycles


def directed():
    for name, pattern in (("isa", r"^seed=(\d+) tests=647312 failures=0$"),
                          ("ldpi", r"^ldpi: tests=100520 failures=0$")):
        path = RESULTS / f"{name}_verify.log"
        text = path.read_text()
        passed = re.findall(pattern, text, re.M)
        require(len(passed) == text.count("RESULT PASS") == 3, path, "expected three passing runs")
        if name == "isa":
            require(passed == ["1", "2", "3"], path, "unexpected seeds")
    for mode in ("off", "on"):
        path = RTL / "runs" / f"stage10_t3_{mode}.log"
        capture(path, r"^indep_fail=0 dep_fail=0 burst_fail=0 odd_fail=0 squash_fail=0 stream_fail=0$")
        capture(path, r"^SUCCESS!")
        print(f"X10 {mode}: {capture(path, '^warm cycles: .*')}")
    for variant, eligible in (("stock", 0), ("dual", 6), ("dual_o2", 0), ("align", 7)):
        times = []
        for core in ("x7", "x10"):
            path = RTL / "runs" / f"control_{core}_{variant}.log"
            capture(path, r"^rand_fail=0 clear_fail=0 wrap_fail=0 near_fail=0 false_fail=0 squash_fail=0 gemm_fail=0$")
            capture(path, r"^SUCCESS!")
            times.append(int(capture(path, r"^warm cycles: .*4x16x192 \(96 inner iterations\) (\d+)$")))
        delta = times[0] - times[1]
        require(delta == eligible * 92, path, "cycle delta differs from static schedule prediction")
        print(f"GEMM {variant}: X7 {times[0]}, X10 {times[1]}, saved {delta}")


def synthesis():
    print("DC: cached core, cell and non-macro area in um^2; frequency from edge periods")
    metrics = {}
    for name in ("base", "x7", "x9", "x10", "x7_opt"):
        tag = name.split("_")[0] + "_cache_" + ("opt" if name.endswith("_opt") else "nopt")
        area, qor, freq = (DC / f"{prefix}_{tag}.rep" for prefix in ("area", "qor", "fmax"))
        check_area(area.read_text())
        cell = float(capture(qor, r"^  Cell Area:\s+([\d.]+)"))
        macro = float(capture(qor, r"^  Macro/Black Box Area:\s+([\d.]+)"))
        mhz = float(capture(freq, r"^fmax ([\d.]+) MHz"))
        periods = re.findall(r"^(?:rise|fall) (?:rise|fall)\s+[-\d.]+\s+([\d.]+)", freq.read_text(), re.M)
        require(len(periods) == 4 and abs(mhz - 1000 / max(map(float, periods))) < 0.051,
                freq, "inconsistent edge timing")
        require(abs(macro - 2410521.539) < 1, qor, "wrong macro area")
        if name != "x7_opt":
            hierarchy = area.read_text()
            require(("dstream_PA_BITS56_OFFSETLEN6_NSTREAMS8" in hierarchy) == (name == "x9"),
                    area, "unexpected stream tracker configuration")
            require(("dual.dualissue" in hierarchy) == (name == "x10"),
                    area, "unexpected pair detector configuration")
        print(f"{tag:18} {cell:13,.2f}  logic {cell-macro:10,.2f}  {mhz:.1f} MHz")
        metrics[name] = cell, mhz
    return metrics


def main():
    directed()
    full_model()
    cycles = cached()
    hardware = synthesis()
    a0, f0 = hardware["base"]
    a7, f7 = hardware["x7"]
    speed = cycles["B0"] / cycles["B8"] * f7 / f0
    print(f"Projection B8 vs B0: {speed:.2f}x time, {speed*a0/a7:.2f}x per total area")
    a9, f9 = hardware["x9"]
    same_clock = cycles["B8"] / cycles["X9"] * a7 / a9
    print(f"X9 vs X7 performance/area: {same_clock:.5f}x at equal clocks, "
          f"{same_clock*f9/f7:.5f}x at slack-derived clocks")
    print("PASS: archived evidence checks only; no new simulation or sign-off.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"FAIL: {exc}")
