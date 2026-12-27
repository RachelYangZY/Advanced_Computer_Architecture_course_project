#!/usr/bin/env python3
"""Check *static* X10 pairing conditions in a RISC-V objdump -d (or -S -d).

Assumes 64-byte I-cache lines. This cannot determine hits, pipeline stalls,
flushes or execution counts. Those need RTL evidence.
"""
from pathlib import Path
import re
import sys


def inspect(path):
    insns = {}
    for line in path.read_text(errors="replace").splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s+([0-9a-f]{4}(?:[0-9a-f]{4})?)\s", line)
        if match:
            insns[int(match[1], 16)] = int(match[2], 16)
    if not insns:
        raise ValueError(f"{path}: expected RISC-V disassembly")
    candidates = eligible = 0
    for pc, mac in insns.items():
        load = insns.get(pc - 4, 0)
        # Custom-1 I, funct3=3; custom-0 R, funct7=0x2b, funct3=2, rd<16.
        if load & 0x707f != 0x302b or mac & 0xfe00787f != 0x5600200b:
            continue
        candidates += 1
        reasons = []
        if pc % 4:
            reasons.append("unaligned")
        if pc % 64 + 8 > 64:
            reasons.append("line crossing")
        if insns.get(pc + 4, 0) & 3 != 3:
            reasons.append("no 32-bit follower")
        writes = {(load >> 7) & 31, (load >> 15) & 31}
        if writes & {(mac >> 15) & 31, (mac >> 20) & 31}:
            reasons.append("RAW dependency")
        eligible += not reasons
        print(f"  MAC 0x{pc:08x}: {', '.join(reasons) or 'eligible'}")
    print(f"{path}: {eligible}/{candidates} adjacent pairs pass static gates")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: x10_pairs.py FILE.objdump ...")
    for arg in sys.argv[1:]:
        inspect(Path(arg))
