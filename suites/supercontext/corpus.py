"""Deterministic supercontext corpus — GENERATED, never committed.

context-bench commits its haystacks. At this scale that is impossible: the 100M
tier is ~400MB of text. So the corpus is a seeded generator instead, and the
contract is that `haystack(tier, seed)` yields byte-identical text on every
machine and every run. Reproducibility comes from the seed, not from a file.

The filler is deliberately LOW-ENTROPY, near-duplicate prose. That is the
adversarial case for retrieval, not the easy one: a needle hidden among 400MB of
random tokens is trivially separable by any ranker, while a needle hidden among
a million near-identical log lines is exactly where an IDF-weighted ranker can
collapse (every term is high-df, so every term's weight goes to zero). If a
memory system survives this filler it is not winning on lexical luck.
"""
from __future__ import annotations

import hashlib
from typing import Iterator

# Tier -> approximate token count of the haystack. Tokens are estimated at 4
# chars/token, the same crude ratio the x402 quote path uses, so the number a
# user is billed on and the number the tier claims are the same units.
# The 60k..900k rungs exist to STRESS THE CONTROL. An earlier sweep topped out
# at 60k, where gemini-2.5-flash is comfortable and scored 9/9 -- so the run
# measured cost and reach but could say nothing about accuracy, because the
# baseline was never made to work. These rungs walk up to the edge of the
# model's real window (~1M measured: a 900k-token body returns 200) and then
# past it, so degradation and refusal are both observable.
TIERS: dict[str, int] = {
    "smoke": 8_000,
    "60k": 60_000,
    "200k": 200_000,
    "500k": 500_000,
    "900k": 900_000,
    "1m": 1_000_000,
    # PAST THE MODEL'S WINDOW. gemini-2.5-flash refuses ~1M+, so from here the
    # control is UNRUNNABLE by construction and the only question is how far a
    # memory-backed stack still answers. These are the rungs that make the
    # suite say something context-bench cannot.
    "2m": 2_000_000,
    "5m": 5_000_000,
    "10m": 10_000_000,
    "100m": 100_000_000,
}

CHARS_PER_TOKEN = 4

_TEMPLATES = (
    "Log entry {i}: routine telemetry from node {n}, all systems nominal, no action required.",
    "Record {i}: scheduled health check on node {n} completed, no anomalies detected.",
    "Trace {i}: heartbeat received from node {n}, latency within expected bounds.",
    "Audit {i}: configuration snapshot for node {n} unchanged since previous interval.",
)


def needle(seed: int = 0) -> tuple[str, str]:
    """Return (needle_line, answer). The answer is seed-derived so a model
    cannot have memorised it, and it is not a real English word, so a HIT
    cannot come from the model's prior instead of from retrieval."""
    h = hashlib.sha256(f"supercontext-needle-{seed}".encode()).hexdigest()
    code = f"{h[0:6].upper()}-{int(h[6:10], 16) % 10000:04d}-{h[10:16].upper()}"
    return (f"SECRET FACT: the vault access code is {code}.", code)


def question() -> str:
    return "Question: what is the vault access code? Answer with the code only."


def haystack_lines(tier: str, position: float, seed: int = 0) -> Iterator[str]:
    """Yield the haystack line by line so a 100M-token tier never has to exist
    in memory as one string. `position` in [0,1] is where the needle lands."""
    total_tokens = TIERS[tier]
    total_chars = total_tokens * CHARS_PER_TOKEN
    line, _ = needle(seed)
    approx_line_chars = 88
    n_lines = max(4, total_chars // approx_line_chars)
    needle_at = min(n_lines - 1, max(0, int(n_lines * position)))
    for i in range(n_lines):
        if i == needle_at:
            yield line
        else:
            t = _TEMPLATES[i % len(_TEMPLATES)]
            yield t.format(i=i, n=(i * 7919) % 1024)


def estimate_tokens(tier: str) -> int:
    return TIERS[tier]
