#!/usr/bin/env python3
"""Per-op cycle profile of whole-model CV-Wally RTL runs.

usage: rtl_model_profile.py NAME=rtl.log[:spike.log] ...

rtl.log   simulator log with the model's PROF/TOTAL/CHECK/RESULT lines (scripts/ws/ws.sh run)
spike.log optional Spike log of the same build: per-op instret must be identical (checked and reported)

Prints markdown: a summary per run (cycles, instret, CPI, result, time at 550 MHz), then per op kind
cycles, share, CPI and stall cycles (cycles - instret) for every run, then the 15 most expensive ops of
the last run.
"""
import re
import sys
from collections import OrderedDict, defaultdict

PROF = re.compile(r"PROF op=(\d+) kind=(\S+) macs=(\d+) instret=(\d+) cycles=(\d+)")
TOTAL = re.compile(r"TOTAL instret=(\d+) cycles=(\d+)")
CHECK = re.compile(r"CHECK t\d+ n=\d+ mismatches=(\d+) max_diff=\d+ top1=(\d+) golden_top1=(\d+)")


def parse(path):
    ops, total, checks, result = [], None, [], None
    with open(path, errors="replace") as f:
        for line in f:
            if m := PROF.search(line):
                ops.append(tuple(int(g) if g.isdigit() else g for g in m.groups()))
            elif m := TOTAL.search(line):
                total = (int(m[1]), int(m[2]))
            elif m := CHECK.search(line):
                checks.append((int(m[1]), int(m[2]), int(m[3])))
            elif "RESULT" in line:
                result = line.strip().split("RESULT", 1)[1].strip()
    return ops, total, checks, result


def main(argv):
    runs = OrderedDict()
    for arg in argv:
        name, paths = arg.split("=", 1)
        rtl, _, spike = paths.partition(":")
        runs[name] = (parse(rtl), parse(spike) if spike else None)

    print("| run | cycles | instret | CPI | ms at 550 MHz | outputs | top-1 | instret vs Spike |")
    print("|---|---:|---:|---:|---:|---|---|---|")
    for name, ((ops, total, checks, result), ref) in runs.items():
        if not total:
            print(f"| {name} | incomplete ({len(ops)} ops) | | | | | | |")
            continue
        ins, cyc = total
        top = f"{checks[-1][1]} (golden {checks[-1][2]})" if checks else "-"
        match = "-"
        if ref:
            same = [a[3] == b[3] for a, b in zip(ops, ref[0])]
            match = "identical" if all(same) and len(ops) == len(ref[0]) else f"{same.count(False)} ops differ"
        print(f"| {name} | {cyc:,} | {ins:,} | {cyc / ins:.3f} | {cyc / 550e3:,.1f} | {result} | {top} | {match} |")

    kinds = OrderedDict()
    for (ops, _, _, _), _ in runs.values():
        for op in ops:
            kinds.setdefault(op[1], None)
    per = {}
    for name, ((ops, total, _, _), _) in runs.items():
        d = defaultdict(lambda: [0, 0])
        for _, kind, _, ins, cyc in ops:
            d[kind][0] += ins
            d[kind][1] += cyc
        per[name] = (d, sum(v[1] for v in d.values()) or 1)
    print()
    head = "| op kind | " + " | ".join(f"{n} cycles | {n} % | {n} CPI | {n} stall cycles" for n in runs) + " |"
    print(head)
    print("|---|" + "---:|---:|---:|---:|" * len(runs))
    order = sorted(kinds, key=lambda k: -per[list(runs)[-1]][0][k][1])
    for k in order:
        cells = []
        for n in runs:
            d, tot = per[n]
            ins, cyc = d[k]
            cells.append(f"{cyc:,} | {100 * cyc / tot:.1f} | {cyc / ins if ins else 0:.3f} | {cyc - ins:,}")
        print(f"| {k} | " + " | ".join(cells) + " |")

    last = list(runs)[-1]
    ops = runs[last][0][0]
    print(f"\nMost expensive ops ({last}):\n")
    print("| op | kind | MACs | cycles | CPI | cycles/MAC |")
    print("|---|---|---:|---:|---:|---:|")
    for op in sorted(ops, key=lambda o: -o[4])[:15]:
        idx, kind, macs, ins, cyc = op
        print(f"| {idx} | {kind} | {macs:,} | {cyc:,} | {cyc / ins if ins else 0:.3f} | {cyc / macs if macs else 0:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
