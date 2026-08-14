#!/usr/bin/env python3
"""leCore as an MTEB encoder — answers "how does it benchmark in comparison?"

Shaw asked for MTEB. This wraps the SAME encoder the zoo uses in production
(hrr-context/service/rank.py :: item_vector) behind MTEB's model interface, so
the number that comes out is the number that is live, not a research variant.

WHAT LECORE IS, IN MTEB TERMS: a training-free sparse-ish VSA encoder. Every
token gets a fixed deterministic random vector (fnv1a-seeded), a passage is the
IDF-weighted bundle of its top-k token atoms, and retrieval is cosine. No neural
net, no training data, no GPU, no index build. That places it in the same family
as random indexing / LSA, NOT in the same family as a trained bi-encoder.

SO THE EXPECTED RESULT IS THAT IT LOSES to trained embedding models on MTEB, and
by a lot on semantic tasks where question and answer share no vocabulary. Logged
here BEFORE the run so the outcome cannot be re-framed after the fact. What it
should be competitive on is lexical-overlap retrieval, and what it should win
outright is cost: ~$3.50/month of CPU against an embedding API bill.
"""
from __future__ import annotations

import os
import sys
import numpy as np

SERVICE = os.environ.get(
    "HRR_SERVICE_DIR",
    "/Users/stacc/New Folder With Items/hrr-context/service",
)
sys.path.insert(0, SERVICE)
os.environ.setdefault("LECORE_PATH", "/Users/stacc/core/leCore")

from rank import item_vector, DIM  # noqa: E402


class LecoreEncoder:
    """MTEB 2.x EncoderProtocol over the LIVE production encoder.

    encode() takes a DataLoader of batches (each a dict with "text"), returns
    (n, DIM) float32. similarity is plain cosine — leCore's whole retrieval
    story is cosine over superposed vectors, so anything else would be
    benchmarking a different system than the one that is deployed.
    """

    mteb_model_meta = None  # set in main()

    @staticmethod
    def _vec(s: str) -> np.ndarray:
        v = np.asarray(item_vector(s or ""), dtype=np.float32)
        return v if v.shape[0] == DIM else np.zeros(DIM, dtype=np.float32)

    def encode(self, inputs, *, task_metadata=None, hf_split=None,
               hf_subset=None, prompt_type=None, **kwargs):
        del task_metadata, hf_split, hf_subset, prompt_type, kwargs
        texts = []
        for batch in inputs:
            if isinstance(batch, dict):
                t = batch.get("text")
                if t is None:  # some tasks carry title+body separately
                    title = batch.get("title") or [""] * len(batch.get("body", []))
                    body = batch.get("body") or []
                    t = [f"{a} {b}".strip() for a, b in zip(title, body)]
                texts.extend(t)
            else:
                texts.extend(list(batch))
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        out = np.stack([self._vec(t) for t in texts]).astype(np.float32)
        # a zero row (no surviving tokens) must STAY zero, not become nan —
        # one nan row poisons the entire similarity matrix silently.
        n = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, n, out=out, where=n > 0)
        return out

    def similarity(self, a, b):
        a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
        if a.ndim == 1: a = a[None, :]
        if b.ndim == 1: b = b[None, :]
        return a @ b.T

    def similarity_pairwise(self, a, b):
        a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
        return np.sum(a * b, axis=-1)


def main():
    import mteb
    from mteb.models.model_meta import ModelMeta

    tasks = os.environ.get("MTEB_TASKS", "SciFact,NFCorpus,ArguAna").split(",")
    tasks = [t.strip() for t in tasks if t.strip()]
    out_dir = os.environ.get("MTEB_OUT", "/tmp/mteb_lecore")

    model = LecoreEncoder()
    model.mteb_model_meta = ModelMeta(
        loader=None,
        memory_usage_mb=None,
        name="lecore/hrr-vsa",
        revision="live-2026-08-14",
        release_date="2026-08-14",
        languages=["eng-Latn"],
        n_parameters=0,              # genuinely zero — no learned weights
        max_tokens=None,
        embed_dim=DIM,
        license="mit",
        open_weights=True,
        public_training_code=None,
        public_training_data=None,
        framework=["NumPy"],
        similarity_fn_name="cosine",
        use_instructions=False,
        training_datasets=None,      # trained on nothing
    )

    print(f"leCore MTEB: dim={DIM}, tasks={tasks}", flush=True)
    selected = mteb.get_tasks(tasks=tasks)
    results = mteb.MTEB(tasks=selected).run(
        model, output_folder=out_dir, encode_kwargs={"batch_size": 64},
        overwrite_results=True,
    )
    print("\n=== RESULTS ===", flush=True)
    for r in results:
        try:
            main_score = r.scores["test"][0]["main_score"]
        except Exception:
            main_score = None
        print(f"{r.task_name:<16} main_score={main_score}", flush=True)


if __name__ == "__main__":
    main()
