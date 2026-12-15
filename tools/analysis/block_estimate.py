#!/usr/bin/env python3
"""Whole-model estimate from one transformer block (the "one-block RTL method").

DeiT-Tiny = stem (ops 0-7) + 12 identical blocks (block b = ops 8+52b .. 59+52b) + head (ops 632-647).
    estimate = stem + 12 * block 0 + head
for every PROF counter (cycles, instret and the MODEL_HPM event fields).

usage:
  block_estimate.py NAME=log[,log...] ...   logs with PROF lines covering ops 0-59 and 632-647
                                            (e.g. an RTL run of ops 0:60 and one of 632:648)
  block_estimate.py --validate NAME=full_log ...
                                            full-model logs: estimate vs measured total, and the
                                            spread of the 12 block totals
"""
import re
import sys
from collections import defaultdict

STEM, BLOCK0, NBLK, BLK_OPS, HEAD = range(0, 8), range(8, 60), 12, 52, range(632, 648)
PROF = re.compile(r"^PROF op=(\d+) kind=(\S+) (.*)$")


def read(paths):
    ops = {}
    for path in paths:
        for line in open(path, errors="replace"):
            m = PROF.match(line.strip())
            if m:
                f = dict(kv.split("=") for kv in m.group(3).split())
                ops[int(m.group(1))] = (m.group(2), {k: int(v) for k, v in f.items()})
    return ops


def total(ops, rng, key):
    return sum(ops[i][1].get(key, 0) for i in rng if i in ops)


def estimate(ops):
    missing = [i for r in (STEM, BLOCK0, HEAD) for i in r if i not in ops]
    if missing:
        sys.exit(f"missing ops {missing[:5]}... ({len(missing)})")
    keys = [k for k in ops[min(ops)][1] if k != "macs"]
    return {k: total(ops, STEM, k) + NBLK * total(ops, BLOCK0, k) + total(ops, HEAD, k) for k in keys}, keys


def main(argv):
    validate = argv[:1] == ["--validate"]
    for arg in argv[1:] if validate else argv:
        name, paths = arg.split("=", 1)
        ops = read(paths.split(","))
        est, keys = estimate(ops)
        if validate:
            for k in ("instret", "cycles"):
                meas = total(ops, range(0, 648), k)
                blocks = [total(ops, range(8 + BLK_OPS * b, 8 + BLK_OPS * (b + 1)), k) for b in range(NBLK)]
                print(f"{name} {k}: measured {meas:,} estimate {est[k]:,} error {100.0 * (est[k] - meas) / meas:+.3f}% "
                      f"| block min {min(blocks):,} max {max(blocks):,} (spread {100.0 * (max(blocks) - min(blocks)) / blocks[0]:.2f}% of block 0)")
        else:
            print(f"{name}: " + " ".join(f"{k}={est[k]:,}" for k in keys))
            by_kind = defaultdict(lambda: defaultdict(int))
            for i in list(STEM) + list(BLOCK0) + list(HEAD):
                w = NBLK if i in BLOCK0 else 1
                kind, f = ops[i]
                for k in keys:
                    by_kind[kind][k] += w * f.get(k, 0)
            rows = sorted(by_kind.items(), key=lambda kv: -kv[1].get("cycles", 0))
            if "dcs" in keys:
                stall_table(est, rows)
            else:
                print("| op kind | " + " | ".join(keys) + " |")
                print("|---|" + "---:|" * len(keys))
                for kind, f in rows:
                    print(f"| {kind} | " + " | ".join(f"{f[k]:,}" for k in keys) + " |")


MISPREDICT_PENALTY = 2  # branches resolve in Execute: a mispredict flushes Fetch and Decode


def stall_table(est, rows):
    """Cycle breakdown from the MODEL_HPM counters: each cycle is an instruction retiring or one stall cause.
    D$/I$ miss cycles can overlap each other and the other stalls, so "other" (the remainder) can go negative."""
    parts = [("D$ miss", lambda f: f["dcs"]), ("I$ miss", lambda f: f["ics"]), ("load-use", lambda f: f["lds"]),
             ("mul/xrq use", lambda f: f["mds"]), ("store", lambda f: f["sts"]),
             ("mispredict", lambda f: MISPREDICT_PENALTY * f["bpw"])]
    total_cyc = est["cycles"]
    print(f"\nCPI {total_cyc / est['instret']:.3f}; D$ miss rate {100.0 * est['dcm'] / est['dca']:.2f}% of {est['dca']:,} accesses")
    print("| op kind | cycles | % of cycles | instret | CPI | retire | " + " | ".join(p for p, _ in parts) + " | other |")
    print("|---|---:|---:|---:|---:|---:|" + "---:|" * (len(parts) + 1))
    for kind, f in list(rows) + [("**total**", est)]:
        cyc = f["cycles"]
        stalls = [g(f) for _, g in parts]
        other = cyc - f["instret"] - sum(stalls)
        pct = lambda x: f"{100.0 * x / cyc:.1f}%" if cyc else "-"
        print(f"| {kind} | {cyc:,} | {100.0 * cyc / total_cyc:.1f}% | {f['instret']:,} | {cyc / max(f['instret'], 1):.2f} | "
              f"{pct(f['instret'])} | " + " | ".join(pct(s) for s in stalls) + f" | {pct(other)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
