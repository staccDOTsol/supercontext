"""Offline paired replays. Run in a new Python process per upstream revision."""
import argparse
import ast
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from sources import ARMS, REPO, digest, verify

SIZES = (50000, 200000, 1000000)
K, BUDGET = 8, 2048
QUESTION = "Port the {} effect to Rust. Find the Python implementation and iterator."
TRIALS = 3


def timed(fn, *args, **kwargs):
    t = time.perf_counter_ns()
    result = fn(*args, **kwargs)
    return result, time.perf_counter_ns() - t


def signature(items):
    return digest(json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode())


def summary_ns(samples):
    ordered = sorted(samples)
    return {"median_ms": statistics.median(samples) / 1e6,
            "p95_ms": ordered[(95 * len(samples) - 1) // 100] / 1e6}


def decoys(adv):
    result = {}
    for k in (8, 20):
        published = json.loads((REPO / f"results/adversarial_k{k}.json").read_text())
        cfg = published["config"]
        if cfg["k"] != k or adv.QUESTION != published["query"]:
            raise ValueError("Archived task changed")
        rows = []
        timings = {name: [] for name in adv.RANKERS}
        for count in cfg["decoy_counts"]:
            for density in cfg["densities"] if count else cfg["densities"][:1]:
                for name in adv.RANKERS:
                    row, duration = timed(adv.run_cell, name, count, density, cfg["seeds"], k,
                                          cfg["lines"], cfg["lines_per_doc"])
                    rows.append(row)
                    timings[name].append(duration)
        if len(rows) != len(published["rows"]):
            raise ValueError("Wrong number of cells")
        result[str(k)] = {"rows": rows, "cell_ns_including_corpus": timings,
                          "equal_rows": sum(x == y for x, y in zip(rows, published["rows"]))}
    return result


def cold_cost(cost):
    # Read the exact query literals without executing main(), which also calls a model.
    tree = ast.parse((REPO / "cost_bench.py").read_text())
    queries, = [ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "queries"]
    result = {}
    for n in SIZES:
        docs = cost.corpus(n, workers=1)
        # One official harness measurement plus one independent, unbatched trace.
        original = cost.bench_lecore(docs, queries)
        engine, build = timed(cost.BM25, docs)
        traces = [timed(engine.rank, q, top=10) for q in queries]
        result[n] = {"docs": len(docs), "docs_sha256": signature(docs), "original": original,
                     "original_ttfa_ms": 1000 * original["index_s"] + original["query_ms"],
                     "index_ns": build, "single_query_ns": [ns for _, ns in traces],
                     "first_result_ns": build + traces[0][1],
                     "top10": [[i for i, _ in ranking] for ranking, _ in traces]}
        del engine
    return result


def ttfx_corpus(refs):
    # Freeze the period chunker across engines. Paths label the ground truth only.
    import importlib.util
    file = refs / ARMS["aug15"] / "holographic/caching_and_storage/holographic_knowledgestore.py"
    spec = importlib.util.spec_from_file_location("period_chunker", file)
    chunker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chunker)
    src = refs / "terminaltexteffects"
    files = [refs / "ttfx/plan.md", *sorted(src.rglob("*.py"))]
    docs, paths, gold = [], [], {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(src).as_posix() if path != files[0] else "plan.md"
        pieces = chunker.chunk_text(text, max_chars=600)
        docs.extend(pieces)
        paths.extend([name] * len(pieces))
        if name.startswith("terminaltexteffects/effects/effect_"):
            command = re.search(r'^    return "([a-z]+)",', text, re.M)[1]
            declaration = re.search(r'^class \w+Iterator\(', text, re.M)[0]
            gold[command] = (name, declaration)
    if len(files) != 145 or len(gold) != 37:
        raise ValueError("Incomplete challenge input")
    return docs, paths, gold


def measure(ranking, docs, paths, target):
    if len(ranking) != K or len(set(ranking)) != K:
        raise ValueError("Expected eight distinct candidates")
    name, declaration = target
    retained = bytearray()
    correct = 0
    found = False
    for i in ranking:
        piece = docs[i].encode()[:BUDGET - len(retained)]
        if paths[i] == name:
            correct += len(piece)
            found |= declaration.encode() in piece
        retained.extend(piece)
    if len(retained) != BUDGET:
        raise ValueError("Underfilled evidence budget")
    return {"ids": ranking, "top1": paths[ranking[0]] == name, "file_at_8": name in [paths[i] for i in ranking],
            "target_bytes": correct, "iterator_in_budget": found, "retained_sha256": digest(retained)}


def ttfx(refs, adv):
    (docs, paths, gold), chunk_ns = timed(ttfx_corpus, refs)
    out = {"chunks": len(docs), "corpus_sha256": signature(list(zip(paths, docs))),
           "chunk_and_read_ns": chunk_ns, "query": QUESTION, "budget_bytes": BUDGET, "k": K}
    queries = [(name, QUESTION.format(name)) for name in sorted(gold)]
    for method in ("bm25", "substring"):
        builds, samples, rows, first = [], [], {}, []
        for rep in range(TRIALS):
            if method == "bm25":
                engine, duration = timed(adv.BM25, docs)
                def search(q):
                    return engine.rank(q, top=K, expand=True)
            else:
                duration = 0
                def search(q):
                    return adv.rank_substring(docs, q, K)
            builds.append(duration)
            for j, (name, q) in enumerate(queries):
                ranked, elapsed = timed(search, q)
                if j == 0:
                    first.append(duration + elapsed)
                samples.append(elapsed)
                row = measure([i for i, _ in ranked], docs, paths, gold[name])
                if row != rows.setdefault(name, row):
                    raise ValueError("Nondeterministic rankings")
            if method == "bm25":
                del engine
        out[method] = {"index_ns": builds, "first_result_ns": first, "rank_ns": samples,
                       "rank": summary_ns(samples), "effects": rows,
                       **{key: sum(r[key] for r in rows.values()) for key in
                          ("top1", "file_at_8", "iterator_in_budget", "target_bytes")}}
    return out


def run(root, arm):
    rev = root / "refs" / ARMS[arm]
    os.environ["LECORE_PATH"] = os.environ["HRR_SERVICE_DIR"] = str(rev)
    sys.path.insert(0, str(REPO))
    import adversarial_bench as adv
    import cost_bench as cost
    if Path(sys.modules[adv.BM25.__module__].__file__).resolve().parents[2] != rev:
        raise ValueError("Wrong BM25 loaded")
    return {"sha": ARMS[arm], "decoys": decoys(adv), "ttfx": ttfx(root / "refs", adv),
            "cost": cold_cost(cost)}


def compare(root, output):
    import numpy as np
    data = {"manifest_sha256": verify(root), "python": platform.python_version(),
            "numpy": np.__version__, "os": platform.system(), "machine": platform.machine(),
            "arms": {}}
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
           "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    for arm in ARMS:
        print("Measuring", arm, flush=True)
        res = subprocess.check_output([sys.executable, "-B", __file__, str(root), "--arm", arm],
                                      env=env, timeout=300)
        trial = json.loads(res)
        data["arms"][arm] = trial
        print("Exact rows", [v["equal_rows"] for v in trial["decoys"].values()],
              "TTFX hits", trial["ttfx"]["bm25"]["iterator_in_budget"], flush=True)
    for cohort in data["arms"].values():
        baseline = data["arms"]["aug14"]
        if any(v["docs_sha256"] != baseline["cost"][n]["docs_sha256"] for n, v in cohort["cost"].items()):
            raise ValueError("Different timing workload")
        if cohort["ttfx"]["corpus_sha256"] != baseline["ttfx"]["corpus_sha256"]:
            raise ValueError("Different TTFX inputs")
    output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--arm", choices=ARMS)
    a = p.parse_args()
    if a.arm:
        verify(a.directory)
        print(json.dumps(run(a.directory.resolve(), a.arm)))
    elif a.output:
        compare(a.directory.resolve(), a.output)
    else:
        p.error("Provide a JSON output file")
