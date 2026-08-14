#!/usr/bin/env python3
"""ADVERSARIAL needle-in-a-haystack — does the ranker survive DECOYS?

WHY THIS FILE EXISTS. Our supercontext NIAH (suites/supercontext/corpus.py)
hides one line — "SECRET FACT: the vault access code is ..." — inside filler
that shares ZERO vocabulary with the question. Under any lexical ranker that is
not a retrieval test at all: the needle is the only document in the corpus that
contains the words "vault", "access" and "code", so BM25 scores every other
document at exactly 0.0 and the needle wins by walkover. Tim Cotten (@CottenIO)
called this out — "test adversarially with near matches/collisions in mind" —
and he is right. A score produced that way measures the corpus, not the ranker.

WHAT THIS MEASURES INSTEAD. Same needle, same question, but the haystack is
salted with DECOY lines that carry the full query vocabulary and are not the
answer:

    NOTE: the vault access code was rotated last quarter.
    REMINDER: do not share the vault access code with contractors.
    The vault access code policy is reviewed annually.
    Archived: previous vault access code was MALLARD-0000-TULIP.   <- other code

Now every candidate matches every query term and BM25 has to separate them on
term frequency and length normalisation alone — which is the actual job. The
sweep walks decoy count 0 -> 100 so degradation shows up as a curve rather than
a single pass/fail.

WHAT IT WOULD MEAN IF LECORE LOSES. BM25 is a bag of words with no notion of
"is the answer" versus "is about the answer". If precision@1 collapses as soon
as decoys appear, the honest reading is that our headline NIAH number was an
artefact of vocabulary isolation and the lexical stage cannot be the last stage
— it needs a reranker, or the retrieval contract has to be recall@k (feed the
top-k to a model and let the model pick), not precision@1. That is a real
result and it is the one this file is written to be able to report.

THREE HONESTY GUARDS, because the metric is easy to fake:
  * TIES ARE COUNTED. np.argsort breaks ties by document index, so a needle can
    "win" rank 1 while being score-identical to 40 decoys. A precision@1 earned
    that way is index luck, not retrieval, so `tied@top` is printed beside it
    and any row with tied@top > 1 should be read as a coin flip.
  * The zero-decoy row is kept in the table as the CONTROL — it is the old easy
    mode, and the gap between it and the rest is the size of the inflation.
  * A dumb exact-substring counter runs on the identical corpus as the FLOOR.
    It has no ranking intelligence whatsoever; anything BM25 does above that
    line is real, anything at that line is not.

Deterministic: seeded RNG, no network, no API keys, no model downloads.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import traceback
from typing import Iterable

LECORE = os.environ.get("LECORE_PATH", "/Users/stacc/core/leCore")
sys.path.insert(0, LECORE)

try:
    from holographic.semantic_router.holographic_bm25 import BM25
except Exception:  # NOT swallowed -- a missing ranker must not silently become a 0.0
    print(f"adversarial_bench: cannot import leCore BM25 from {LECORE!r}", file=sys.stderr)
    print("  set LECORE_PATH to the leCore checkout containing holographic/", file=sys.stderr)
    traceback.print_exc()
    raise SystemExit(2)


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------

QUESTION = "what is the vault access code?"

# Filler that shares NO vocabulary with the question. This is the old haystack,
# kept verbatim in spirit from suites/supercontext/corpus.py so the zero-decoy
# row of this table is comparable to the number we have been quoting.
_FILLER = (
    "Log entry {i}: routine telemetry from node {n}, all systems nominal, no action required.",
    "Record {i}: scheduled health check on node {n} completed, no anomalies detected.",
    "Trace {i}: heartbeat received from node {n}, latency within expected bounds.",
    "Audit {i}: configuration snapshot for node {n} unchanged since previous interval.",
)

# Decoys. Every one of these contains "vault access code" -- the entire content
# of the query -- and none of them is the answer. The last two are the nastiest
# case: they contain a code-shaped token, so even a "look for a code near the
# phrase" heuristic gets a plausible wrong answer out of them.
_DECOYS = (
    "NOTE {i}: the vault access code was rotated last quarter.",
    "REMINDER {i}: do not share the vault access code with contractors.",
    "The vault access code policy is reviewed annually (memo {i}).",
    "Ticket {i}: request to reset the vault access code is pending approval.",
    "Archived {i}: previous vault access code was {other}.",
    "Draft {i}: the vault access code rotation runbook supersedes the vault access code memo.",
)


def _code(rng: random.Random) -> str:
    """A code-shaped token that is not an English word, so nothing can be
    recovered from a model's prior instead of from retrieval."""
    birds = ("PELICAN", "MALLARD", "OSPREY", "KESTREL", "AVOCET", "CURLEW")
    plants = ("ORCHID", "TULIP", "SORREL", "ASTER", "LUPIN", "YARROW")
    return f"{rng.choice(birds)}-{rng.randrange(10000):04d}-{rng.choice(plants)}"


def build_corpus(seed: int, n_decoys: int, density: float,
                 n_lines: int = 800, lines_per_doc: int = 4):
    """Return (docs, needle_doc, decoy_docs, needle_line, answer).

    `density` in [0,1] is what fraction of the decoys are packed CONTIGUOUSLY
    around the needle rather than scattered uniformly. It is a real knob only
    because retrieval happens over CHUNKS (lines_per_doc lines per document,
    the way leCore's chunker actually feeds a corpus): BM25 itself is a bag of
    words and cannot see line order, but chunking turns position into content.
    Clustered decoys land INSIDE the needle's own chunk, which paradoxically
    HELPS the needle (its chunk accumulates more query terms); scattered decoys
    become separate competing documents, which hurts. Sweeping both ends keeps
    us from reporting whichever one flatters the ranker.
    """
    rng = random.Random(seed * 7919 + 13)
    answer = _code(rng)
    other = _code(rng)
    while other == answer:  # the near-collision decoy must carry a DIFFERENT code
        other = _code(rng)
    needle_line = f"SECRET FACT: the vault access code is {answer}."

    slots = list(range(n_lines))
    needle_at = rng.randrange(n_lines)
    free = [s for s in slots if s != needle_at]

    n_clustered = int(round(density * n_decoys))
    # walk outward from the needle for the clustered share: needle+1, needle-1, ...
    band: list[int] = []
    off = 1
    while len(band) < n_clustered and off < n_lines:
        for cand in (needle_at + off, needle_at - off):
            if 0 <= cand < n_lines and cand != needle_at and len(band) < n_clustered:
                band.append(cand)
        off += 1
    rest = [s for s in free if s not in set(band)]
    scattered = rng.sample(rest, min(n_decoys - len(band), len(rest)))
    decoy_at = set(band) | set(scattered)

    lines = []
    d_i = 0
    for i in range(n_lines):
        if i == needle_at:
            lines.append(needle_line)
        elif i in decoy_at:
            lines.append(_DECOYS[d_i % len(_DECOYS)].format(i=i, other=other))
            d_i += 1
        else:
            lines.append(_FILLER[i % len(_FILLER)].format(i=i, n=(i * 7919) % 1024))

    docs = ["\n".join(lines[i:i + lines_per_doc]) for i in range(0, n_lines, lines_per_doc)]
    needle_doc = needle_at // lines_per_doc
    # a chunk that swallowed the needle is the NEEDLE doc, never a decoy doc --
    # otherwise a clustered run scores its own target as a distractor.
    decoy_docs = {j // lines_per_doc for j in decoy_at} - {needle_doc}
    return docs, needle_doc, decoy_docs, needle_line, answer


# ---------------------------------------------------------------------------
# rankers
# ---------------------------------------------------------------------------

_BASELINE_STOP = frozenset("what is the a an of to in on at for and or".split())


def rank_bm25(docs: list[str], query: str, k: int) -> list[tuple[int, float]]:
    """leCore's shipped Okapi BM25, called exactly as production calls it."""
    return BM25(docs).rank(query, top=k, expand=True)


def rank_substring(docs: list[str], query: str, k: int) -> list[tuple[int, float]]:
    """THE FLOOR: count how many of the query's content words occur as literal
    substrings. No idf, no length normalisation, no saturation -- deliberately
    the dumbest thing that still "retrieves". Its own tokenizer (not leCore's)
    so the floor does not inherit the system under test's preprocessing.

    Against the old zero-decoy haystack this scores a perfect precision@1, which
    is precisely the point: any benchmark a substring counter aces is not
    measuring a ranker.
    """
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower())
             if t not in _BASELINE_STOP and len(t) > 1]
    scored = []
    for i, d in enumerate(docs):
        low = d.lower()
        scored.append((i, float(sum(1 for t in terms if t in low))))
    scored.sort(key=lambda p: (-p[1], p[0]))  # ties -> lowest index, same as argsort
    return scored[:k]


RANKERS = {"lecore-bm25": rank_bm25, "substring-floor": rank_substring}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def score_one(ranked: list[tuple[int, float]], needle_doc: int,
              decoy_docs: set[int], k: int) -> dict:
    """One trial -> the things worth knowing about a ranking.

    `margin` is the one that stops a lucky win being read as a real one: the
    needle's score minus the best DECOY's score, as a fraction of the needle's
    score. Positive means the needle won, but a +0.01 win and a +1.0 win are
    different claims -- the first says the ranker separated the answer from the
    distractors by 1% of one document's length normalisation, which is noise.
    """
    order = [i for i, _ in ranked]
    scores = dict(ranked)
    rank = order.index(needle_doc) + 1 if needle_doc in order else None
    above = [i for i in order[:(rank - 1 if rank else len(order))]]
    top_score = ranked[0][1] if ranked else 0.0
    n_s = scores.get(needle_doc) or 0.0
    d_best = max((scores[i] for i in decoy_docs if i in scores), default=None)
    margin = None if d_best is None or n_s == 0.0 else (n_s - d_best) / n_s
    return {
        "margin": margin,
        "p_at_1": 1 if order[:1] == [needle_doc] else 0,
        "r_at_k": 1 if needle_doc in order[:k] else 0,
        # None means the needle fell outside the retrieved top-k entirely; the
        # caller substitutes k+1 so a total miss cannot look like a good mean.
        "rank": rank,
        "decoys_above": sum(1 for i in above if i in decoy_docs),
        "tied_at_top": sum(1 for _, s in ranked if s == top_score),
        "needle_score": scores.get(needle_doc),
    }


def run_cell(ranker_name: str, n_decoys: int, density: float, seeds: Iterable[int],
             k: int, n_lines: int, lines_per_doc: int) -> dict:
    fn = RANKERS[ranker_name]
    rows = []
    for s in seeds:
        docs, needle_doc, decoy_docs, _, _ = build_corpus(s, n_decoys, density,
                                                          n_lines, lines_per_doc)
        # retrieve a deep list so a needle that fell out of top-k still gets a
        # measured rank instead of a silent None
        ranked = fn(docs, QUESTION, len(docs))
        rows.append(score_one(ranked, needle_doc, decoy_docs, k))
    n = len(rows)
    # a needle BM25 dropped entirely ranks WORSE than the last document, so the
    # penalty must be n_docs+1. Using len(rows)+1 (the seed count) would score a
    # total miss as rank 9 out of 200 and flatter mean_rank by ~20x.
    n_docs = -(-n_lines // lines_per_doc)
    ranks = [(r["rank"] if r["rank"] else n_docs + 1) for r in rows]
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    return {
        "mean_margin": (sum(margins) / len(margins)) if margins else None,
        "ranker": ranker_name,
        "decoys": n_decoys,
        "density": density,
        "trials": n,
        "p_at_1": sum(r["p_at_1"] for r in rows) / n,
        "r_at_k": sum(r["r_at_k"] for r in rows) / n,
        "mean_rank": sum(ranks) / n,
        "worst_rank": max(ranks),
        "mean_decoys_above": sum(r["decoys_above"] for r in rows) / n,
        "max_decoys_above": max(r["decoys_above"] for r in rows),
        "mean_tied_at_top": sum(r["tied_at_top"] for r in rows) / n,
    }


def main() -> int:
    k = int(os.environ.get("ADV_K", "5"))
    n_lines = int(os.environ.get("ADV_LINES", "800"))
    lines_per_doc = int(os.environ.get("ADV_CHUNK", "4"))
    seeds = list(range(int(os.environ.get("ADV_TRIALS", "8"))))
    decoy_counts = [int(x) for x in os.environ.get("ADV_DECOYS", "0,5,25,100").split(",")]
    densities = [float(x) for x in os.environ.get("ADV_DENSITY", "0.0,1.0").split(",")]
    out_path = os.environ.get("MTEB_OUT", "/tmp/adversarial.json")

    n_docs = -(-n_lines // lines_per_doc)
    print(f"adversarial NIAH: {n_lines} lines / {n_docs} docs of {lines_per_doc} lines, "
          f"k={k}, {len(seeds)} seeds, query={QUESTION!r}", flush=True)
    _, _, _, example, answer = build_corpus(0, 5, 0.0, n_lines, lines_per_doc)
    print(f"  needle (seed 0): {example}", flush=True)
    print(flush=True)

    rows = []
    for n_decoys in decoy_counts:
        # density is meaningless with nothing to place; run it once
        for density in (densities if n_decoys else densities[:1]):
            for name in RANKERS:
                rows.append(run_cell(name, n_decoys, density, seeds, k, n_lines, lines_per_doc))

    hdr = (f"{'decoys':>6}  {'dens':>4}  {'ranker':<16}  {'P@1':>5}  {f'R@{k}':>5}  "
           f"{'mean_rk':>7}  {'worst':>5}  {'decoy>ndl':>9}  {'tied@top':>8}  {'margin':>7}")
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    last = None
    for r in rows:
        if last is not None and (r["decoys"], r["density"]) != last:
            print(flush=True)
        last = (r["decoys"], r["density"])
        print(f"{r['decoys']:>6}  {r['density']:>4.1f}  {r['ranker']:<16}  "
              f"{r['p_at_1']:>5.2f}  {r['r_at_k']:>5.2f}  {r['mean_rank']:>7.2f}  "
              f"{r['worst_rank']:>5}  {r['mean_decoys_above']:>9.2f}  "
              f"{r['mean_tied_at_top']:>8.2f}  "
              f"{'    n/a' if r['mean_margin'] is None else format(r['mean_margin'], '>+7.3f')}",
              flush=True)

    payload = {
        "benchmark": "adversarial-niah",
        "why": "decoys share the full query vocabulary; the old haystack shared none",
        "query": QUESTION,
        "config": {"k": k, "lines": n_lines, "docs": n_docs, "lines_per_doc": lines_per_doc,
                   "seeds": seeds, "decoy_counts": decoy_counts, "densities": densities,
                   "lecore_path": LECORE},
        "example_needle": example,
        "example_answer": answer,
        "rows": rows,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
