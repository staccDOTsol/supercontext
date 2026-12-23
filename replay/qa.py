"""Replay the October 11 TTFX index experiment and audit its preserved query evidence."""
import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from sources import ARMS, HERE, LECORE, digest, git

BASE = "before_user_changes"
DOC = "doc_major_only"
REVISIONS = {
    BASE: ARMS["aug14"],
    DOC: "3ca013be67b6e37ffb271337549432bba2c467af",
    "query_tf_fix": "5f07acb6bb06493dda547656572221bf0cb825ab",
    "pinned_current": "21abb4f4bdbe98cad0ec223bec9cab28148e73d9",
}
TTFX = "921bd551c308c235e01c5867f0199efe0691c271"
SRC = "holographic/semantic_router/holographic_bm25.py"
TOPK = "holographic/misc/holographic_determinism.py"
SUPPLEMENTS = {
    "bm25.zip": ("23520787", "document-major-bm25", "f8aac50e9c80b50b65cc6eb0243d75c623f63646b6ffe71567280b118a048c0f"),
    "porting.zip": ("23520793", "retrieval-porting-evaluation", "89862c9229198eeecbe3c991a1abcebffcfb0e194c08d56f2cb021a30e76d349"),
}
MANIFEST = HERE / "qa-sha256.json"


def fetch(root):
    repo = root / "refs/ttfx-qa"
    if not repo.exists():
        repo.mkdir(parents=True)
        git(repo, "init", "-q")
        git(repo, "remote", "add", "origin", "https://github.com/omacom/ttfx.git")
        git(repo, "config", "remote.origin.promisor", "true")
        git(repo, "config", "remote.origin.partialclonefilter", "blob:none")
        git(repo, "sparse-checkout", "set", "--no-cone", "/src/", "/Cargo.toml", "/Cargo.lock")
        git(repo, "fetch", "--depth", "1", "--no-tags", "origin", TTFX)
        git(repo, "checkout", "-q", "--detach", "FETCH_HEAD")
    for rel, sha in json.loads(MANIFEST.read_text())["modules"].items():
        download(root / "refs" / rel, f"https://raw.githubusercontent.com/{LECORE}/{rel}", sha)
    for file, (record, name, sha) in SUPPLEMENTS.items():
        url = f"https://zenodo.org/api/records/{record}/files/{name}-supplement.zip/content"
        download(root / "evidence" / file, url, sha)


def download(out, url, sha):
    if not out.exists():
        with urllib.request.urlopen(url, timeout=30) as r:
            b = r.read(200000)
        if digest(b) != sha:
            raise ValueError(f"Download checksum mismatch for {out.name}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b)


def supplement(root, file):
    path = root / "evidence" / file
    if digest(path.read_bytes()) != SUPPLEMENTS[file][2]:
        raise ValueError(f"Bad archive {file}")
    with zipfile.ZipFile(path) as z:
        entries = json.loads(z.read("supplement/package-hashes.json"))["files"]
        items = {e["file"]: z.read("supplement/" + e["file"]) for e in entries}
        for e in entries:
            if digest(items[e["file"]]) != e["sha256"]:
                raise ValueError("Bad package entry")
    return items


def corpus(repo):
    if git(repo, "rev-parse", "HEAD") != TTFX or git(repo, "status", "--porcelain"):
        raise ValueError("Incorrect or modified TTFX tree")
    locators, docs = [], []
    paths = sorted((repo / "src").rglob("*.rs"))
    # Compare raw checkout bytes to the Git objects, independently of the locator digest.
    blobs = {}
    for record in git(repo, "ls-tree", "-r", TTFX, "--", "src/").splitlines():
        metadata, name = record.split("\t", 1)
        if name.endswith(".rs"):
            blobs[name] = metadata.split()[2]
    if set(blobs) != {path.relative_to(repo).as_posix() for path in paths}:
        raise ValueError("Wrong source file set")
    for f in paths:
        raw = f.read_bytes()
        name = f.relative_to(repo).as_posix()
        git_object = b"blob %d\0" % len(raw) + raw
        if hashlib.sha1(git_object).hexdigest() != blobs[name]:
            raise ValueError(f"Git object mismatch for {name}")
        lines = raw.decode("utf-8").splitlines()
        for i in range(0, len(lines), 60):
            body = "\n".join(f"{j:04d}: {line}" for j, line in enumerate(lines[i:i+80], i+1))
            docs.append(body)
            locators.append({"path": f.relative_to(repo).as_posix(), "start": i + 1,
                             "end": min(i + 80, len(lines)), "sha256": digest(body.encode())})
    if len(paths) != 117 or len(docs) != 808:
        raise ValueError("Incomplete Rust corpus")
    return docs, locators


def inventory(refs, locators):
    files = [f"{rev}/{SRC}" for rev in REVISIONS.values()] + [f"{REVISIONS['pinned_current']}/{TOPK}"]
    return {"ttfx": TTFX, "modules": {f: digest((refs / f).read_bytes()) for f in files},
            "locators_sha256": digest(json.dumps(locators, sort_keys=True, separators=(",", ":")).encode())}


def audit(version, locators):
    timings = version["query_ms_raw_by_task"]
    samples = [x for calls in timings.values() for x in calls]
    fits = version["index_ms_raw"]
    if len(fits) != 5 or statistics.median(fits) != version["index_ms_median"]:
        raise ValueError("Bad fit summary")
    if len(timings) != 10 or any(len(calls) != 15 for calls in timings.values()):
        raise ValueError("Wrong historical sample count")
    if statistics.median(samples) != version["query_ms_median_all_calls"]:
        raise ValueError("Bad query summary")
    if sorted(timings) != sorted(t["task_id"] for t in version["tasks"]):
        raise ValueError("Historical timing and retrieval IDs disagree")
    covered, checked = [], 0
    for task in version["tasks"]:
        top = task["top3"]
        if [r["rank"] for r in top] != [1, 2, 3]:
            raise ValueError("Bad retention")
        indices = [r["chunk_index"] for r in top]
        if len(set(indices)) != 3 or not all(0 <= i < len(locators) for i in indices):
            raise ValueError("Invalid retained chunk IDs")
        for r in top:
            loc = locators[r["chunk_index"]]
            if any(r[k] != value for k, value in loc.items()):
                raise ValueError(f"Chunk drift at {r['chunk_index']}")
            checked += 1
        hits = [any(flags) for flags in zip(*(r["covers_gold_spans"] for r in top), strict=True)]
        if not hits or all(hits) != task["all_gold_in_top3"] or hits != [r <= 3 for r in task["gold_best_ranks"]]:
            raise ValueError("Inconsistent archived evidence")
        if all(hits):
            covered.append(task["task_id"])
    if checked != 30:
        raise ValueError("Missing records")
    return {"fit_median_ms": statistics.median(fits), "pooled_rank_median_ms": statistics.median(samples),
            "covered_ids": covered, "checked_locators": checked}


def load_engines(refs, history):
    sys.path.insert(0, str(refs / REVISIONS["pinned_current"]))
    engines, code = {}, {}
    for name, rev in REVISIONS.items():
        path = refs / rev / SRC
        b = path.read_bytes()
        if history[name]["commit"] != rev or digest(b.strip()) != history[name]["source_sha256"]:
            raise ValueError("Published module hash mismatch")
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        engines[name] = m.BM25
        tree = ast.parse(b)
        cls = next(t for t in tree.body if isinstance(t, ast.ClassDef) and t.name == "BM25")
        cls.body = [t for t in cls.body if getattr(t, "name", None) != "__init__"]
        code[name] = ast.dump(tree)
    if code[BASE] != code[DOC]:
        raise ValueError("Unexpected source changes outside the constructor")
    return engines


def postings(engine):
    # Stable order; include term boundaries, array shapes, dtypes and exact bytes.
    h = hashlib.sha256()
    for term, arrays in sorted(engine._postings.items()):
        h.update(json.dumps(term).encode() + b"\n")
        for arr in arrays:
            h.update(f"{arr.dtype.str} {arr.shape}\n".encode())
            h.update(arr.tobytes())
    return {"vocabulary": len(engine._postings), "pairs": sum(len(v[0]) for v in engine._postings.values()),
            "sha256": h.hexdigest()}


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in tasks.json")
    return obj


def read_tasks(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("Only the original tasks.json can be used")
    raw = json.loads(data, object_pairs_hook=unique_object)
    tasks = raw.get("tasks", raw) if isinstance(raw, dict) else raw
    if isinstance(tasks, list):
        tasks = unique_object([(t.get("task_id", t.get("id")), t) for t in tasks])
    if set(tasks) != {f"Q{i:02}" for i in range(1, 11)}:
        raise ValueError("Expected Q01 through Q10")
    if not all(isinstance(t.get("question"), str) and t["question"].strip() for t in tasks.values()):
        raise ValueError("Missing question text")
    return {k: t["question"] for k, t in tasks.items()}


def query_run(engine, queries, saved):
    measurements = {}
    for task in saved["tasks"]:
        key = task["task_id"]
        query = queries[key]
        times = []
        for _ in range(15):
            t = time.perf_counter_ns()
            ranked = engine.rank(query, top=3, expand=False)
            times.append(time.perf_counter_ns() - t)
            if ranked != [(r["chunk_index"], r["score"]) for r in task["top3"]]:
                raise ValueError(f"Top-three result drift at {key}")
        measurements[key] = {"rank_ns": times, "scores_sha256": digest(engine.scores(query).tobytes()),
                             "same_as_archive": True, "top3": ranked,
                             "archived_all_gold_in_top3": task["all_gold_in_top3"]}
    return measurements


def audit_inputs(root):
    items = supplement(root, "bm25.zip")
    archive = json.loads(items["results.json"])
    evidence = {row["id"]: row for row in json.loads(items["source-hashes.json"])["original_evidence"]}
    if evidence["original-tasks"]["sha256"] != archive["tasks_sha256"]:
        raise ValueError("Disagreeing task hashes")
    versions = archive["versions"]
    refs = root / "refs"
    docs, locators = corpus(refs / "ttfx-qa")
    lock = inventory(refs, locators)
    if lock != json.loads(MANIFEST.read_text()) or archive["ttfx_commit"] != TTFX:
        raise ValueError("Inputs changed")
    historic = {k: audit(v, locators) for k, v in versions.items()}
    if versions[BASE]["tasks"] != versions[DOC]["tasks"]:
        raise ValueError("Different archived retrieval outputs")
    counts = {}
    for version in versions.values():
        for task in version["tasks"]:
            for r in task["top3"]:
                i = r["chunk_index"]
                counts[i] = counts.get(i, 0) + 1
    report = {
        "ttfx": TTFX, "verified_git_blobs": len({loc["path"] for loc in locators}),
        "reconstructed_chunks": len(docs), "reconstructed_locators_sha256": lock["locators_sha256"],
        "verified_locator_occurrences": sum(counts.values()), "distinct_archived_chunks": len(counts),
        "chunks_without_archived_locator": len(docs) - len(counts),
        "archived_locations": [dict(locators[i], index=i, occurrences=counts[i]) for i in sorted(counts)],
        "archived_query_summary": historic, "tasks_sha256": archive["tasks_sha256"],
        "results_manifest_sha256": archive["corpus_manifest_sha256"],
        "source_list_manifest_sha256": evidence["original-corpus-manifest"]["sha256"],
        "original_manifest_available": False, "original_prompts_in_supplement": False,
    }
    return docs, archive, report


def measure(root, tasks_file=None):
    initial_load = os.getloadavg()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Run with PYTHONHASHSEED=0")
    docs, archive, report = audit_inputs(root)
    queries = read_tasks(tasks_file, archive["tasks_sha256"]) if tasks_file else None
    versions = archive["versions"]
    refs = root / "refs"
    historic = report["archived_query_summary"]
    engines = load_engines(refs, versions)
    results = {k: {"commit": rev, "index_ns": [], "cpu_ns": []} for k, rev in REVISIONS.items()}
    order = list(REVISIONS)
    for i in range(-1, 5):
        for k in (order[::-1] if i >= 0 and i % 2 else order):
            gc.collect()
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            index = engines[k](docs, k1=1.5, b=0.75)
            elapsed = time.perf_counter_ns() - start
            cpu_elapsed = time.process_time_ns() - cpu
            row = results[k]
            if i >= 0:
                row["index_ns"].append(elapsed)
                row["cpu_ns"].append(cpu_elapsed)
            fingerprint = postings(index)
            if row.setdefault("postings", fingerprint) != fingerprint:
                raise ValueError("Unstable index")
            if i == 4 and queries:
                row["queries"] = query_run(index, queries, versions[k])
            del index
    for row in results.values():
        row["cpu_median_ms"] = statistics.median(row["cpu_ns"]) / 1e6
        row["fit_median_ms"] = statistics.median(row["index_ns"]) / 1e6
    if results[BASE]["postings"] != results[DOC]["postings"]:
        raise ValueError("Reordering changed postings")
    if queries:
        for k in queries:
            if results[BASE]["queries"][k]["scores_sha256"] != results[DOC]["queries"][k]["scores_sha256"]:
                raise ValueError("Score array mismatch")
    ratio = results[BASE]["fit_median_ms"] / results[DOC]["fit_median_ms"]
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "hash_seed": 0,
            "manifest_sha256": digest(MANIFEST.read_bytes()), "task_file_sha256": archive["tasks_sha256"],
            "archive": historic, "fresh": results, "fresh_queries": len(queries) if queries else 0,
            "fresh_cpu_ratio": results[BASE]["cpu_median_ms"] / results[DOC]["cpu_median_ms"],
            "fresh_fit_ratio": ratio, "fresh_postings_equal": True, "source_chunks": len(docs),
            "rank_code_unchanged": True, "initial_load": initial_load, "final_load": os.getloadavg()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "audit", "run"])
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--tasks", type=Path)
    a = p.parse_args()
    if a.action == "fetch":
        fetch(a.directory.resolve())
    elif a.action == "audit":
        _, _, report = audit_inputs(a.directory.resolve())
        serialized = json.dumps(report, indent=2) + "\n"
        if a.output:
            a.output.write_text(serialized)
        else:
            print(serialized, end="")
    elif a.output:
        result = measure(a.directory.resolve(), a.tasks)
        a.output.write_text(json.dumps(result, indent=2) + "\n")
        print("Fit ratio", result["fresh_fit_ratio"], "fresh questions", result["fresh_queries"])
    else:
        p.error("Supply --output for run")
