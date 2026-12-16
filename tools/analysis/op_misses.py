#!/usr/bin/env python3
"""Per-op D-cache misses and stall cycles of block 0 (ops 8-59) from RTL PROF logs (MODEL_HPM build).

usage: op_misses.py NAME=blk.log ...
Prints one Markdown table per log: op, kind, MACs, instructions, cycles, D$ misses, D$ stall cycles,
cycles per miss, and misses per 1,000 MACs (GEMM-type ops).
"""
import re
import sys

PROF = re.compile(r"^PROF op=(\d+) kind=(\S+) (.*)$")


def read(path):
    ops = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = PROF.match(line.strip())
            if m:
                ops[int(m.group(1))] = (m.group(2), {k: int(v) for k, v in (kv.split("=") for kv in m.group(3).split())})
    return ops


def main(argv):
    for arg in argv:
        name, path = arg.split("=", 1)
        ops = read(path)
        print(f"\n### {name}, block 0 (ops 8-59)\n")
        print("| op | kind | MACs | instructions | cycles | D$ misses | D$ stall cycles | cycles/miss | misses/1k MACs |")
        print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        tot = {"instret": 0, "cycles": 0, "dcm": 0, "dcs": 0}
        for i in range(8, 60):
            kind, v = ops[i]
            for k in tot:
                tot[k] += v[k]
            per_mac = f"{1000 * v['dcm'] / v['macs']:.2f}" if v["macs"] else ""
            cpm = f"{v['dcs'] / v['dcm']:.1f}" if v["dcm"] else ""
            print(f"| {i} | {kind} | {v['macs']:,} | {v['instret']:,} | {v['cycles']:,} | {v['dcm']:,} | {v['dcs']:,} | "
                  f"{cpm} | {per_mac} |")
        print(f"| | **block total** | | {tot['instret']:,} | {tot['cycles']:,} | {tot['dcm']:,} | {tot['dcs']:,} | "
              f"{tot['dcs'] / tot['dcm']:.1f} | |")


if __name__ == "__main__":
    main(sys.argv[1:])
