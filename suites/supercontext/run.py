#!/usr/bin/env python3
"""supercontext — NIAH past the model's window.

WHY THIS SUITE EXISTS. context-bench measures retrieval *inside* a context the
model can actually attend to, so its ceiling is the model's window; every arm is
scored on the same axis (did it find the needle). Past the window there is no
axis, because the control does not score badly — it CANNOT RUN. A 100M-token
body is a 413 or a context_length_exceeded, not a wrong answer.

So this suite scores three outcomes, never two:

  HIT         answered, needle recovered
  MISS        answered, needle not recovered   <- a real quality failure
  UNRUNNABLE  the endpoint refused the body    <- a capability ceiling

Collapsing UNRUNNABLE into MISS would let a memory system claim it "beat" a
model that was never given a chance to compete, which is the exact dishonesty
this file is written to avoid. The headline metric is therefore not accuracy but
MAX RUNNABLE CONTEXT: the largest tier at which a stack still answers correctly.

Exit codes follow the memperf/recall-bench contract:
  0  budgets pass · 1  a budget regressed · 2  nothing measurable
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import TIERS, haystack_lines, needle, question  # noqa: E402

HERE = Path(__file__).resolve().parent
POSITIONS = {"start": 0.02, "middle": 0.5, "end": 0.97}


def build_prompt(tier: str, position: float, seed: int) -> str:
    return "\n".join(haystack_lines(tier, position, seed)) + "\n\n" + question()


def ask(base_url: str, api_key: str, model: str, prompt: str, timeout: int) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 40,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "content-type": "application/json",
        "authorization": f"Bearer {api_key}",
    })
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf8", "replace")[:400]
        return {"status": "UNRUNNABLE", "http": e.code, "detail": raw, "s": time.time() - t0}
    except Exception as e:  # timeout, connection reset on a giant body, ...
        return {"status": "UNRUNNABLE", "http": None, "detail": str(e)[:200], "s": time.time() - t0}
    # A 200 IS NOT A RUN. Gateways in front of a model (OpenRouter, and our own
    # zoo) answer context_length_exceeded with HTTP 200 and an error body, or
    # with an empty choices array. Scoring that as MISS would credit a memory
    # system with beating a model that never got to compete -- measured: a
    # 965,019-token body returned 200 in 16.3s with no choices and no usage.
    # Absence of a usable completion is a CAPABILITY CEILING, not a wrong answer.
    if j.get("error") or not j.get("choices"):
        err = j.get("error")
        detail = (json.dumps(err) if err else "200 with empty choices")[:400]
        return {"status": "UNRUNNABLE", "http": 200, "detail": detail, "s": time.time() - t0}
    txt = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = j.get("usage") or {}
    return {"status": "OK", "text": txt.strip(), "prompt_tokens": usage.get("prompt_tokens"),
            "s": time.time() - t0}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "x"))
    p.add_argument("--model", default=os.environ.get("SUPERCONTEXT_MODEL", "google/gemini-2.5-flash"))
    p.add_argument("--arm", default="unnamed", help="label for this run (control|lecore|...)")
    p.add_argument("--tiers", default="smoke,1m")
    p.add_argument("--positions", default="start,middle,end")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--out", default=str(HERE / "results"))
    a = p.parse_args()

    if not a.base_url:
        print("supercontext: --base-url (or OPENAI_BASE_URL) required", file=sys.stderr)
        return 2

    tiers = [t.strip() for t in a.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in TIERS:
            print(f"unknown tier {t!r}; known: {list(TIERS)}", file=sys.stderr)
            return 2
    positions = [x.strip() for x in a.positions.split(",") if x.strip() in POSITIONS]

    _, answer = needle(a.seed)
    rows, measurable = [], 0
    for tier in tiers:
        for pos in positions:
            prompt = build_prompt(tier, POSITIONS[pos], a.seed)
            r = ask(a.base_url, a.api_key, a.model, prompt, a.timeout)
            if r["status"] == "UNRUNNABLE":
                verdict = "UNRUNNABLE"
            else:
                measurable += 1
                verdict = "HIT" if answer in r.get("text", "") else "MISS"
            row = {"arm": a.arm, "tier": tier, "tier_tokens": TIERS[tier], "position": pos,
                   "verdict": verdict, "prompt_tokens": r.get("prompt_tokens"),
                   "seconds": round(r["s"], 2), "http": r.get("http"),
                   "detail": r.get("detail"), "sent_chars": len(prompt)}
            rows.append(row)
            print(f"{tier:>6} {pos:<7} {verdict:<11} sent={len(prompt):>12,}ch "
                  f"seen={r.get('prompt_tokens')} {r['s']:.1f}s "
                  f"{(r.get('detail') or '')[:60]}", flush=True)

    # max runnable context = biggest tier with every probed position HIT
    max_ok = None
    for tier in tiers:
        tr = [r for r in rows if r["tier"] == tier]
        if tr and all(r["verdict"] == "HIT" for r in tr):
            if max_ok is None or TIERS[tier] > TIERS[max_ok]:
                max_ok = tier

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    summary = {
        "suite": "supercontext", "arm": a.arm, "model": a.model, "seed": a.seed,
        "answer": answer, "max_runnable_tier": max_ok,
        "max_runnable_tokens": TIERS[max_ok] if max_ok else 0,
        "hits": sum(1 for r in rows if r["verdict"] == "HIT"),
        "misses": sum(1 for r in rows if r["verdict"] == "MISS"),
        "unrunnable": sum(1 for r in rows if r["verdict"] == "UNRUNNABLE"),
        "total_prompt_tokens_seen": sum(r["prompt_tokens"] or 0 for r in rows),
        "total_chars_sent": sum(r["sent_chars"] for r in rows),
        "rows": rows,
    }
    path = out_dir / f"supercontext_{a.arm}_{stamp}.json"
    path.write_text(json.dumps(summary, indent=1))
    print(f"\narm={a.arm}  HIT={summary['hits']} MISS={summary['misses']} "
          f"UNRUNNABLE={summary['unrunnable']}")
    print(f"max runnable context: {max_ok or 'NONE'} "
          f"({summary['max_runnable_tokens']:,} tokens)")
    print(f"chars sent {summary['total_chars_sent']:,} -> tokens the model saw "
          f"{summary['total_prompt_tokens_seen']:,}")
    print(f"wrote {path}")

    if measurable == 0:
        return 2

    budgets = HERE / "budgets.json"
    if budgets.is_file():
        b = json.loads(budgets.read_text()).get("arms", {}).get(a.arm)
        if b:
            floor = b.get("minMaxRunnableTokens", 0)
            if summary["max_runnable_tokens"] < floor:
                print(f"BUDGET FAIL: max runnable {summary['max_runnable_tokens']:,} "
                      f"< floor {floor:,}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
