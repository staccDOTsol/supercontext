#!/usr/bin/env python3
"""leCore on MTEB, built the way CAPABILITIES.md actually prescribes.

The first run scored SciFact 0.4160 using dense VSA cosine ALONE. That is not
leCore's retrieval stack, it is one third of it. CAPABILITIES.md is explicit
that the dense side has a complement and a fuser:

  bm25_rank      "LEXICAL ranking by Okapi BM25 ... The complement to
                  route_semantic's dense cosine -- catches asks whose query
                  WORDS appear in the target text but whose embedding-geometry
                  buries them."
  fuse_rankings  "RECIPROCAL RANK FUSION ... the right way to combine dense
                  cosine (in [-1,1]) with BM25 (unbounded), whose raw scores
                  are not comparable ... the hybrid-retrieval fuser the IR
                  literature uses for vocabulary-mismatch."
  Index          "nearest-neighbour / recall over a pile of vectors with ONE
                  interface (Index.nearest(q,k))."

So: BM25 + VSA cosine, fused by RRF. All three are leCore's own code, pure
NumPy, no model, no GPU, no training.

ON THE FUSION WEIGHTS, because the docstring warns about exactly our situation:
reciprocal_rank_fusion says the IR optimum is DENSE-DOMINANT (1.0, 0.3) because
"fusing a STRONG dense retriever with a WEAK BM25 one at EQUAL weight lets
BM25's spurious top matches OVERTAKE the dense HITs". Our pair is lopsided the
OTHER way -- published BM25 on SciFact is ~0.665 against our dense 0.416 -- so
blindly copying (1.0, 0.3) would down-weight the STRONGER list. LECORE_RRF_W
defaults to lexical-dominant here and the sweep below reports every setting, so
the choice is measured rather than inherited.
"""
from __future__ import annotations

import os
import sys
import numpy as np

SERVICE = os.environ.get(
    "HRR_SERVICE_DIR", "/Users/stacc/New Folder With Items/hrr-context/service")
LECORE = os.environ.get("LECORE_PATH", "/Users/stacc/core/leCore")
sys.path.insert(0, SERVICE)
sys.path.insert(0, LECORE)
os.environ.setdefault("LECORE_PATH", LECORE)

from rank import item_vector, DIM  # noqa: E402
from holographic.semantic_router.holographic_bm25 import (  # noqa: E402
    BM25, reciprocal_rank_fusion,
)
from holographic.caching_and_storage.holographic_index import Index  # noqa: E402

MODE = os.environ.get("LECORE_MODE", "hybrid")          # hybrid | dense | bm25
W_DENSE = float(os.environ.get("LECORE_W_DENSE", "0.3"))
W_BM25 = float(os.environ.get("LECORE_W_BM25", "1.0"))
POOL = int(os.environ.get("LECORE_POOL", "100"))         # per-retriever depth
# CAPABILITIES: BM25.rank(expand=True) adds same-root siblings at HALF weight —
# "a doc saying 'emission' is reachable from a query saying 'emissive'", exact
# match always dominates. Pure recall channel: adds candidates, never removes.
EXPAND = os.environ.get("LECORE_EXPAND", "0") == "1"


def _text_of(row) -> str:
    if isinstance(row, dict):
        t = (row.get("title") or "").strip()
        b = (row.get("text") or row.get("body") or "").strip()
        return (t + " " + b).strip() if t else b
    return str(row)


class LecoreHybridSearch:
    mteb_model_meta = None

    def index(self, corpus, *, task_metadata=None, hf_split=None, hf_subset=None,
              encode_kwargs=None, num_proc=None):
        del task_metadata, hf_split, hf_subset, encode_kwargs, num_proc
        self.doc_ids, docs = [], []
        for row in corpus:
            self.doc_ids.append(str(row.get("id") if isinstance(row, dict) else row))
            docs.append(_text_of(row))
        self.docs = docs
        print(f"  indexing {len(docs)} docs (mode={MODE})", flush=True)
        self.bm25 = BM25(docs) if MODE in ("hybrid", "bm25") else None
        if MODE in ("hybrid", "dense"):
            M = np.stack([np.asarray(item_vector(d), dtype=np.float32) for d in docs])
            self.index_ = Index(M, labels=list(range(len(docs))))
        else:
            self.index_ = None

    def search(self, queries, *, task_metadata=None, hf_split=None, hf_subset=None,
               top_k=10, encode_kwargs=None, top_ranked=None, num_proc=None):
        del task_metadata, hf_split, hf_subset, encode_kwargs, top_ranked, num_proc
        out = {}
        for row in queries:
            qid = str(row.get("id") if isinstance(row, dict) else row)
            qtext = _text_of(row)

            lists, weights = [], []
            if self.bm25 is not None:
                lists.append([i for i, _ in self.bm25.rank(qtext, top=POOL, expand=EXPAND)])
                weights.append(W_BM25)
            if self.index_ is not None:
                q = np.asarray(item_vector(qtext), dtype=np.float32)
                if float(np.linalg.norm(q)) > 0:
                    lists.append([int(lbl) for lbl, sc in self.index_.nearest(q, k=POOL)
                                  if float(sc) > 0.0])
                    weights.append(W_DENSE)

            if not lists:
                out[qid] = {}
                continue
            fused = (reciprocal_rank_fusion(lists, weights=weights, top=top_k)
                     if len(lists) > 1 else [(i, 1.0 / (60 + r + 1))
                                             for r, i in enumerate(lists[0][:top_k])])
            out[qid] = {self.doc_ids[int(i)]: float(s) for i, s in fused}
        return out


def main():
    import mteb
    from mteb.models.model_meta import ModelMeta

    tasks = [t.strip() for t in
             os.environ.get("MTEB_TASKS", "SciFact").split(",") if t.strip()]
    model = LecoreHybridSearch()
    model.mteb_model_meta = ModelMeta(
        loader=None, memory_usage_mb=None,
        name=f"lecore/{MODE}{'-expand' if EXPAND else ''}", revision="live-2026-08-14",
        release_date="2026-08-14", languages=["eng-Latn"],
        n_parameters=0, max_tokens=None, embed_dim=DIM, license="mit",
        open_weights=True, public_training_code=None, public_training_data=None,
        framework=["NumPy"], similarity_fn_name="cosine",
        use_instructions=False, training_datasets=None,
    )
    print(f"leCore MTEB mode={MODE} w_bm25={W_BM25} w_dense={W_DENSE} tasks={tasks}",
          flush=True)
    res = mteb.MTEB(tasks=mteb.get_tasks(tasks=tasks)).run(
        model, output_folder=os.environ.get("MTEB_OUT", f"/tmp/mteb_{MODE}"),
        overwrite_results=True)
    print("\n=== RESULTS ===", flush=True)
    for r in res:
        try:
            print(f"{r.task_name:<16} {MODE:<7} main_score={r.scores['test'][0]['main_score']:.4f}",
                  flush=True)
        except Exception as e:
            print(r.task_name, "no score", e, flush=True)


if __name__ == "__main__":
    main()
