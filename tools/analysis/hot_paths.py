#!/usr/bin/env python3
"""Hot functions and hot loops of a program from a Spike PC histogram.

usage: hot_paths.py ELF HIST [top_loops]
  ELF   program; ELF with .elf replaced by .dis must exist (riscv64-unknown-elf-objdump -d)
  HIST  stderr of `spike -g ...`

Prints Markdown: instruction-class mix, the functions with the most retired instructions (with their mix),
and the hottest loops. A loop is a maximal run of consecutive instructions of one function that all executed
at least half as often as the run's hottest instruction; it is listed with every instruction's count.
"""

from __future__ import annotations

import bisect
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from instr_mix import CLASSES, LINE, classify, load_dis, load_hist, load_symbols  # noqa: E402


def main() -> None:
    elf, hist_path = sys.argv[1], sys.argv[2]
    top_loops = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    dis = elf.removesuffix(".elf") + ".dis"
    insns = load_dis(dis)
    text = {}
    for line in open(dis, encoding="utf-8", errors="replace"):
        m = LINE.match(line)
        if m:
            text[int(m[1], 16)] = f"{m[3]} {m[4].split('#')[0].strip()}"
    syms = load_symbols(elf)
    starts = [s[0] for s in syms]
    hist = load_hist(hist_path)

    def func(pc: int) -> str:
        i = bisect.bisect_right(starts, pc) - 1
        return syms[i][2] if i >= 0 else "?"

    total = sum(hist.values())
    mix = defaultdict(int)
    fmix = defaultdict(lambda: defaultdict(int))
    for pc, n in hist.items():
        if pc in insns:
            c = classify(*insns[pc])
            mix[c] += n
            fmix[func(pc)][c] += n
    print(f"Retired instructions: {total:,}\n")
    print("| class | instructions | share |\n|---|---:|---:|")
    for c in sorted(CLASSES, key=lambda c: -mix[c]):
        if mix[c]:
            print(f"| {c} | {mix[c]:,} | {100.0 * mix[c] / total:.1f}% |")

    print("\n| function | instructions | share | " + " | ".join(CLASSES) + " |")
    print("|---|---:|---:|" + "---:|" * len(CLASSES))
    for f, m in sorted(fmix.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
        n = sum(m.values())
        print(f"| `{f}` | {n:,} | {100.0 * n / total:.1f}% | "
              + " | ".join(f"{100.0 * m[c] / n:.0f}%" if m[c] else "" for c in CLASSES) + " |")

    # loops: runs of consecutive (by address) instructions within a function with similar counts
    pcs = sorted(pc for pc in hist if pc in insns)
    runs, cur = [], []
    for pc in pcs:
        if cur and (func(pc) != func(cur[-1]) or pc - cur[-1] > 4 or hist[pc] * 2 < max(hist[p] for p in cur)
                    or max(hist[p] for p in cur) * 2 < hist[pc]):
            runs.append(cur)
            cur = []
        cur.append(pc)
    if cur:
        runs.append(cur)
    runs.sort(key=lambda r: -sum(hist[p] for p in r))
    print(f"\n### Hottest loops\n")
    for r in runs[:top_loops]:
        n = sum(hist[p] for p in r)
        iters = max(hist[p] for p in r)
        cls = defaultdict(int)
        for p in r:
            cls[classify(*insns[p])] += 1
        print(f"`{func(r[0])}` {r[0]:#x}-{r[-1]:#x}: {n:,} instructions ({100.0 * n / total:.1f}%), "
              f"{len(r)} instructions per iteration, about {iters:,} iterations; "
              + ", ".join(f"{k} {v}" for k, v in sorted(cls.items(), key=lambda kv: -kv[1])))
        print("```")
        for p in r:
            print(f"{p:8x} {hist[p]:>12,}  {text.get(p, insns[p][1])}")
        print("```")


if __name__ == "__main__":
    main()
