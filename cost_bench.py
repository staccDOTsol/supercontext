#!/usr/bin/env python3
"""COST TO INDEX and TIME TO FIRST ANSWER — leCore vs FAISS+embeddings.

MTEB answers "is retrieval good?" (BM25-tier). This answers the actual pitch:
what does it cost to go from a cold corpus to a first answer.

  TIME TO FIRST ANSWER = model load + index build + one query

A FAISS index does not exist until something embeds the corpus, and that step
is missing from every latency-only comparison.

WHAT IS PARALLELISED, AND WHY IT MATTERS: only the HARNESS — corpus generation
(now a vectorised NumPy draw instead of a per-paragraph Python loop, which
burned 8 minutes single-core at 5M and never emitted a row) and chunking (a
process pool over paragraph-aligned slabs). The SYSTEMS UNDER TEST are left
exactly as they ship: BM25 fits single-threaded because that is how leCore
ships it, and the embedder gets its own batching because that is how it ships.
Speeding up either side would make the comparison a lie about what a user gets.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

LECORE = os.environ.get("LECORE_PATH", "/Users/stacc/core/leCore")
SERVICE = os.environ.get("HRR_SERVICE_DIR",
                         "/Users/stacc/New Folder With Items/hrr-context/service")
sys.path.insert(0, SERVICE); sys.path.insert(0, LECORE)
os.environ.setdefault("LECORE_PATH", LECORE)

from holographic.semantic_router.holographic_bm25 import BM25  # noqa: E402
from holographic.caching_and_storage.holographic_knowledgestore import chunk_text  # noqa: E402

VOCAB = ["telemetry", "node", "latency", "audit", "snapshot", "config",
         "heartbeat", "interval", "nominal", "anomaly", "threshold",
         "checkpoint", "replica", "shard", "cursor", "ledger"]
WORDS_PER_PARA = 40


def _chunk_slab(slab: str):
    return chunk_text(slab, max_chars=600)


def corpus(n_tokens: int, seed: int = 0, workers: int | None = None):
    """Deterministic prose ~n_tokens long, generated vectorised and chunked in
    parallel. Paragraph-aligned slabs, so parallel chunking is byte-identical
    to chunking the whole string at once."""
    rng = np.random.default_rng(seed)
    chars = n_tokens * 4
    approx_para = len("Record 000000: ") + WORDS_PER_PARA * 8
    n_paras = max(4, chars // approx_para)

    # ONE draw for the whole corpus instead of n_paras separate rng calls.
    idx = rng.integers(0, len(VOCAB), size=(n_paras, WORDS_PER_PARA))
    vocab_arr = np.array(VOCAB, dtype=object)
    rows = vocab_arr[idx]                       # (n_paras, 40) object array
    bodies = [" ".join(r) for r in rows]        # C-level join per row
    paras = [f"Record {i}: {b}." for i, b in enumerate(bodies)]

    workers = workers or min(32, (os.cpu_count() or 8))
    # slabs split ON paragraph boundaries -> chunking each independently gives
    # the same pieces as chunking the concatenation
    per = max(1, len(paras) // workers)
    slabs = ["\n\n".join(paras[i:i + per]) for i in range(0, len(paras), per)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        out = []
        for pieces in ex.map(_chunk_slab, slabs):
            out.extend(pieces)
    return out


def bench_lecore(docs, queries):
    t0 = time.time(); bm = BM25(docs); t_index = time.time() - t0   # as shipped
    t0 = time.time()
    for q in queries:
        bm.rank(q, top=10)
    return {"index_s": t_index, "query_ms": (time.time() - t0) / len(queries) * 1000}


def bench_faiss(docs, queries):
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
    except ImportError as e:
        return {"error": f"not installed: {e}"}
    t0 = time.time()
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    t_load = time.time() - t0
    t0 = time.time()
    emb = m.encode(docs, batch_size=256, show_progress_bar=False,
                   convert_to_numpy=True, normalize_embeddings=True)
    t_embed = time.time() - t0
    t0 = time.time()
    idx = faiss.IndexFlatIP(emb.shape[1]); idx.add(emb.astype(np.float32))
    t_build = time.time() - t0
    t0 = time.time()
    qe = m.encode(queries, convert_to_numpy=True, normalize_embeddings=True)
    idx.search(qe.astype(np.float32), 10)
    return {"model_load_s": t_load, "index_s": t_embed + t_build,
            "embed_s": t_embed, "query_ms": (time.time() - t0) / len(queries) * 1000}


def main():
    sizes = [int(x) for x in os.environ.get("SIZES", "50000,200000,1000000").split(",")]
    queries = ["which node reported an anomaly above threshold",
               "audit snapshot interval for the replica shard",
               "latency nominal heartbeat cursor ledger"]
    print(f"{'tokens':>10} {'docs':>7} {'gen_s':>7} | {'leCore idx':>11} {'q ms':>7} | "
          f"{'FAISS idx':>10} {'q ms':>7} | {'TTFA leCore':>12} {'TTFA FAISS':>11}",
          flush=True)
    for n in sizes:
        t0 = time.time(); docs = corpus(n); t_gen = time.time() - t0
        lc = bench_lecore(docs, queries)
        fa = bench_faiss(docs, queries)
        if "error" in fa:
            print(f"{n:>10,} {len(docs):>7} {t_gen:>6.1f}s | {lc['index_s']:>10.2f}s "
                  f"{lc['query_ms']:>6.1f} | FAISS {fa['error']}", flush=True)
            continue
        ttfa_lc = lc["index_s"] + lc["query_ms"] / 1000
        ttfa_fa = fa["model_load_s"] + fa["index_s"] + fa["query_ms"] / 1000
        print(f"{n:>10,} {len(docs):>7} {t_gen:>6.1f}s | {lc['index_s']:>10.2f}s "
              f"{lc['query_ms']:>6.1f} | {fa['index_s']:>9.2f}s {fa['query_ms']:>6.1f} | "
              f"{ttfa_lc:>11.2f}s {ttfa_fa:>10.2f}s", flush=True)


if __name__ == "__main__":
    main()
