"""Check committed evidence without building, fetching inputs or contacting any services."""
import decimal
import json
from statistics import median

from sources import HERE, LOCK, REPO, digest


def read(name):
    return json.loads((REPO / "results" / (name + ".json")).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_qa():
    report = read("ttfx-qa-audit")
    locked = json.loads((HERE / "qa-sha256.json").read_bytes())
    check(report["ttfx"] == locked["ttfx"] and report["verified_git_blobs"] == 117, "source revision")
    check(report["reconstructed_locators_sha256"] == locked["locators_sha256"], "corpus digest")
    rows = report["archived_locations"]
    unique = {r["index"] for r in rows}
    check(len(rows) == len(unique) == report["distinct_archived_chunks"] == 22, "distinct chunks")
    check(sum(r["occurrences"] for r in rows) == report["verified_locator_occurrences"] == 120,
          "archived positions")
    check(report["reconstructed_chunks"] == len(unique) + report["chunks_without_archived_locator"] == 808,
          "corpus coverage")
    print("Archive  120 positions across 22 distinct chunks of 808")
    expected_postings = read("ttfx-qa")["fresh"]["before_user_changes"]["postings"]
    for name in ("ttfx-qa-first", "ttfx-qa", "ttfx-qa-third"):
        run = read(name)
        check(run["manifest_sha256"] == digest((HERE / "qa-sha256.json").read_bytes()), "QA lock")
        check(run["source_chunks"] == 808 and run["fresh_queries"] == 0, "QA scope")
        check(run["archive"] == report["archived_query_summary"], "unmatched archive")
        check(run["task_file_sha256"] == report["tasks_sha256"], "wrong task set")
        for entry in run["archive"].values():
            check(len(entry["covered_ids"]) == 8 and entry["checked_locators"] == 30, "archive coverage")
        fits = run["fresh"]
        for row in fits.values():
            for field, metric in (("index_ns", "fit_median_ms"), ("cpu_ns", "cpu_median_ms")):
                if field == "cpu_ns" and name.endswith("-first"):
                    continue
                check(len(row[field]) == 5 and min(row[field]) > 0, "QA samples")
                check(median(row[field]) / 1e6 == row[metric], "QA median")
        base = fits["before_user_changes"]
        doc = fits["doc_major_only"]
        check(expected_postings == base["postings"] == doc["postings"] and base["postings"]["pairs"] == 128907, "postings")
        check(run["rank_code_unchanged"] and run["fresh_postings_equal"], "QA invariant")
        check(run["fresh_fit_ratio"] == base["fit_median_ms"] / doc["fit_median_ms"], "fit ratio")
        if "fresh_cpu_ratio" in run:
            check(run["fresh_cpu_ratio"] == base["cpu_median_ms"] / doc["cpu_median_ms"], "CPU ratio")
        print(f"{name}  {run['fresh_fit_ratio']:.3f}x wall  {run['fresh_queries']} fresh questions")


def verify_retrieval():
    data = read("upstream-replay")["arms"]
    baseline = data["aug14"]
    for k in ("8", "20"):
        saved = read("adversarial_k" + k)["rows"]
        for key, trial in data.items():
            test = trial["decoys"][k]
            count = sum(x == y for x, y in zip(saved, test["rows"], strict=True))
            check(test["equal_rows"] == count, "row comparison")
            if key == "aug14":
                check(count == len(saved), "historical decoy scores")
    for trial in data.values():
        for n, row in trial["cost"].items():
            check(row["docs_sha256"] == baseline["cost"][n]["docs_sha256"], "timing input")
            check(row["first_result_ns"] == row["index_ns"] + row["single_query_ns"][0], "first query")
        tt = trial["ttfx"]
        check(tt["corpus_sha256"] == baseline["ttfx"]["corpus_sha256"], "porting inputs")
        check((tt["k"], tt["budget_bytes"], tt["chunks"]) == (8, 2048, 3923), "retention")
        for method in ("bm25", "substring"):
            arm = tt[method]
            rows = list(arm["effects"].values())
            check(len(rows) == 37 and len(arm["rank_ns"]) == 111, "effect count")
            check(all(len(set(r["ids"])) == len(r["ids"]) == 8 for r in rows), "ranking size")
            check(median(arm["rank_ns"]) / 1e6 == arm["rank"]["median_ms"], "rank time")
            for field in ("top1", "file_at_8", "target_bytes", "iterator_in_budget"):
                check(sum(r[field] for r in rows) == arm[field], field)
    print("Decoys  58/58 historical aggregate rows identical")


def verify_cli():
    cli = read("ttfx-cli")["runs"]
    ledgers = [r["historical"] for r in cli.values() if "historical" in r]
    check(len(ledgers) == 5 and sum(r["asks"] for r in ledgers) == 396, "ledger lines")
    total = sum(decimal.Decimal(r["usd"]) for r in ledgers)
    check(round(total, 6) == decimal.Decimal("117.459300"), "recorded ledger total")
    for name, data in cli.items():
        check(len(data["effects"]) == 37, "effect set")
        passed = sum(x["pass"] for x in data["effects"].values())
        check(passed == data["official_pass"], "official command names")
        if name in ("ttfx", "python"):
            check(passed == 37, "reference rendering")
    gates = read("gates")
    for side, history in (("short", 173), ("long", 183)):
        rows = [r for m in gates["models"].values() for r in m[side].values()]
        check(len(rows) == 185, "gate grid")
        for row in rows:
            c, h = row["cli"], row["helper"]
            check(c["exit"] == h["exit"] == 0 and not c["capped"] and not h["capped"], "invalid process")
            check(row["pass"] == (c["styled_sgr"] > 0 and h["distinct_frames"] >= 2
                  and h["styled_frames"] > 0 and h["printable_frames"] > 0), "style result")
        totals = gates["summary"][side]
        check(history == sum(r["historical_pass"] for r in rows), "historical count")
        check(totals["passed"] == sum(r["pass"] for r in rows), "styled count")
        check(totals["same_status"] == sum(r["pass"] == r["historical_pass"] for r in rows), "agreement")
        check(totals["same_cli_bytes"] == sum(r["same_cli_bytes"] for r in rows), "byte hashes")
        print(f"{side}  {totals['passed']}/185 styled  {totals['same_status']}/185 agree with archive")
    parity = read("ttfx-parity")
    check(len(parity["cases"]) == 354 and parity["binary_sha256"] == cli["ttfx"]["binary_sha256"], "parity inputs")
    for r in parity["cases"]:
        a, b = r["ttfx"], r["python"]
        valid = a["exit"] == b["exit"] == 0 and 0 < a["bytes"] < 64 * 1024**2 and a == b
        check(r["match"] == valid, "parity outcome")
    check(parity["matches"] == sum(r["match"] for r in parity["cases"]), "parity count")
    october = read("ttfx-qa-parity")
    check(october["cached_reference_sha256"] == digest((REPO / "results/ttfx-parity.json").read_bytes()),
          "cached reference provenance")
    check(len(october["cases"]) == 354, "October cases")
    for august, current in zip(parity["cases"], october["cases"], strict=True):
        check(all(current[k] == august[k] for k in ("name", "seed", "python")), "reference drift")
        py, rs = current["python"], current["ttfx"]
        check(current["match"] == (py["exit"] == 0 and 0 < py["bytes"] < 64 * 1024**2 and py == rs),
              "October parity result")
    check(october["matches"] == sum(r["match"] for r in october["cases"]), "October count")
    print(f"Parity  August {parity['matches']}/354  October {october['matches']}/354")


if __name__ == "__main__":
    lock = digest(LOCK.read_bytes())
    for artifact in ("ttfx-cli", "upstream-replay", "gates", "ttfx-parity", "ttfx-qa-parity"):
        check(read(artifact)["manifest_sha256"] == lock, "source manifest mismatch")
    for path, expected in json.loads(LOCK.read_text())["historical"].items():
        check(digest((REPO / path).read_bytes()) == expected, path)
    verify_qa()
    verify_retrieval()
    verify_cli()
