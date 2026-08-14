#!/usr/bin/env python3
"""Stressed sweep: walk the control up to and past its real window, n>1.

Fixes two honest caveats from the first run:
  * "the control was never stressed" -- 60k is comfortable for gemini-2.5-flash,
    so a 9/9 baseline said nothing about accuracy. These rungs climb to 900k
    (near the measured ~1M ceiling) and then past it.
  * "n=9, single run" -- every cell is repeated over SEEDS distinct needles, so
    a cell is a fraction, not a coin flip.

Three outcomes, never two: HIT / MISS / UNRUNNABLE. Folding a refusal into a
wrong answer would credit memory with beating a model that never competed.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import TIERS, haystack_lines, needle, question  # noqa: E402
from run import POSITIONS, ask  # noqa: E402

ARMS = {"control": "http://127.0.0.1:8898/v1", "lecore": "http://127.0.0.1:8899/v1"}
MODEL = "google/gemini-2.5-flash"
TIER_LIST = [t.strip() for t in (sys.argv[1] if len(sys.argv) > 1 else "60k,200k,500k,900k").split(",")]
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

rows = []
for tier in TIER_LIST:
    for pos, frac in POSITIONS.items():
        for seed in range(SEEDS):
            line, answer = needle(seed)
            prompt = "\n".join(haystack_lines(tier, frac, seed)) + "\n\n" + question()
            for arm, base in ARMS.items():
                r = ask(base, "x", MODEL, prompt, 900)
                if r["status"] == "UNRUNNABLE":
                    v = "UNRUNNABLE"
                else:
                    v = "HIT" if answer in r.get("text", "") else "MISS"
                rows.append({"tier": tier, "tier_tokens": TIERS[tier], "pos": pos,
                             "seed": seed, "arm": arm, "verdict": v,
                             "prompt_tokens": r.get("prompt_tokens"),
                             "seconds": round(r["s"], 1)})
                print(f"{tier:>5} {pos:<7} s{seed} {arm:<8} {v:<11} "
                      f"seen={r.get('prompt_tokens')} {r['s']:.1f}s", flush=True)

stamp = time.strftime("%Y%m%dT%H%M%S")
(OUT / f"sweep_{stamp}.json").write_text(json.dumps(rows, indent=1))

agg: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
tok: dict[tuple[str, str], int] = defaultdict(int)
for r in rows:
    agg[(r["tier"], r["arm"])][r["verdict"]] += 1
    tok[(r["tier"], r["arm"])] += r["prompt_tokens"] or 0

n = len(POSITIONS) * SEEDS
print(f"\n=== accuracy per tier (n={n} per cell) ===")
print(f"{'tier':>6} {'control':>26} {'lecore':>26}")
for tier in TIER_LIST:
    cells = []
    for arm in ARMS:
        a = agg[(tier, arm)]
        cells.append(f"{a['HIT']}/{n} HIT {a['MISS']}M {a['UNRUNNABLE']}U {tok[(tier,arm)]:,}tok")
    print(f"{tier:>6} {cells[0]:>26} {cells[1]:>26}")

for arm in ARMS:
    h = sum(agg[(t, arm)]["HIT"] for t in TIER_LIST)
    m = sum(agg[(t, arm)]["MISS"] for t in TIER_LIST)
    u = sum(agg[(t, arm)]["UNRUNNABLE"] for t in TIER_LIST)
    tt = sum(tok[(t, arm)] for t in TIER_LIST)
    print(f"\n{arm}: HIT {h} | MISS {m} | UNRUNNABLE {u} | {tt:,} prompt tokens")
print(f"\nwrote {OUT}/sweep_{stamp}.json")
