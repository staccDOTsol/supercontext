"""Replay the two styled-animation gates from https://doi.org/10.5281/zenodo.23520793.

Run gates.sh first. Effect names and historical outcomes come from the pinned
supplement. The release CLI and debug helper each invoke the real implementation
once per row. The two processes do not share random state.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from render import CAP, CSI, limits
from sources import digest, verify

ARCHIVE = "89862c9229198eeecbe3c991a1abcebffcfb0e194c08d56f2cb021a30e76d349"
INPUTS = {"short": b"HI", "long": b"HELLO WORLD\nBENCHMARK"}
ENV = {"COLUMNS": "40", "LINES": "10", "TERM": "xterm-256color", "LC_ALL": "C"}
SGR = re.compile(rb"\x1b\[([0-9;]*)m")
TIMEOUT = 10


def invoke(command, text):
    with tempfile.TemporaryFile() as out:
        started = time.perf_counter_ns()
        try:
            proc = subprocess.run(command, input=text, env=ENV, stdout=out, stderr=subprocess.DEVNULL,
                                  timeout=TIMEOUT, preexec_fn=limits)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = None
        ms = (time.perf_counter_ns() - started) / 1e6
        size = out.tell()
        out.seek(0)
        raw = out.read(CAP)
    stats = {"exit": code, "timeout": code is None, "wall_ms": round(ms, 3),
             "bytes": size, "sha256": digest(raw), "capped": size >= CAP}
    return stats, raw


def read_frames(raw):
    index = 0
    while index < len(raw):
        if index + 8 > len(raw):
            raise ValueError("Truncated frame header")
        size = int.from_bytes(raw[index:index + 8], "little")
        index += 8
        if index + size > len(raw):
            raise ValueError("Truncated frame body")
        yield raw[index:index + size]
        index += size


def styled(match):
    return bool(match[1].strip(b"0;"))


def frame_stats(raw):
    seen = set()
    n = styles = visible = 0
    for frame in read_frames(raw):
        n += 1
        seen.add(hashlib.sha256(frame).digest())
        styles += any(styled(m) for m in SGR.finditer(frame))
        visible += bool(CSI.sub(b"", frame).decode("utf-8").strip())
    return {"frames": n, "distinct_frames": len(seen), "styled_frames": styles,
            "printable_frames": visible}


def check(binary, helper, flags, effect, text):
    cli, raw = invoke([binary, *flags, effect], text)
    cli["sgr"] = cli["styled_sgr"] = 0
    for match in SGR.finditer(raw):
        cli["sgr"] += 1
        cli["styled_sgr"] += styled(match)
    del raw
    api, frames = invoke([helper, effect], text)
    if api["exit"] == 0 and not api["capped"]:
        api.update(frame_stats(frames))
    ok = (cli["exit"] == 0 and not cli["capped"] and cli["styled_sgr"] > 0
          and api["exit"] == 0 and not api["capped"] and api["distinct_frames"] >= 2
          and api["styled_frames"] > 0 and api["printable_frames"] > 0)
    return {"pass": ok, "cli": cli, "helper": api}


def load_rows(archive, side, expected):
    data = archive.read(f"supplement/gate-{side}.csv")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    indexed = {(r["model"], r["effect"]): r for r in rows}
    if len(rows) != 185 or set(indexed) != expected:
        raise ValueError("Gate CSV does not cover the pinned model and effect grid")
    return indexed


def diagnose(root, results):
    """Ten additional checks on up to five status discrepancies, never rescored."""
    examples = []
    for name, record in results["models"].items():
        for side, text in INPUTS.items():
            for effect, row in record[side].items():
                if row["pass"] == row["historical_pass"] or len(examples) >= 5:
                    continue
                binary = root / "gate-binaries" / name
                helper = binary.with_name(name + "-helper")
                if (digest(binary.read_bytes()) != record["cli_sha256"] or
                        digest(helper.read_bytes()) != record["helper_sha256"]):
                    raise ValueError("Gate binaries changed after primary run")
                repeats = [check(binary, helper, record["options"], effect, text) for _ in range(10)]
                examples.append({"model": name, "input": side, "effect": effect, "trials": repeats,
                                 "passed": sum(r["pass"] for r in repeats)})
    results["diagnostic_only"] = examples


def main(root, supplement, output):
    if digest(supplement.read_bytes()) != ARCHIVE:
        raise ValueError("Unexpected Zenodo archive")
    results = {"manifest_sha256": verify(root), "supplement_sha256": ARCHIVE,
               "supplement": "https://doi.org/10.5281/zenodo.23520793",
               "platform": platform.system(), "arch": platform.machine(), "env": ENV,
               "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
               "stdin": {side: text.decode() for side, text in INPUTS.items()},
               "timeout_s": TIMEOUT, "max_bytes_per_process": CAP,
               "cli_profile": "release, LTO disabled", "helper_profile": "debug, debug info disabled",
               "summary": {}, "models": {}}
    names = sorted(p.name for p in (root / "refs/ttfx-zoo/alternates").iterdir())
    effects = sorted(f.stem.removeprefix("effect_") for f in
                     (root / "refs/terminaltexteffects/terminaltexteffects/effects").glob("effect_*.py"))
    if len(names) != 5 or len(effects) != 37:
        raise ValueError("Unexpected model or effect count")
    expected = {(name, effect) for name in names for effect in effects}
    with zipfile.ZipFile(supplement) as archive:
        old = {side: load_rows(archive, side, expected) for side in INPUTS}
    binaries = set()
    for name in names:
        binary = root / "gate-binaries" / name
        helper = binary.with_name(name + "-helper")
        flags = (["--frame-delay", "0"] if "openai" in name else
                 ["--frame-rate", "10000"] if "fable" in name or "grok" in name else [])
        record = {"options": flags, "cli_sha256": digest(binary.read_bytes()),
                  "helper_sha256": digest(helper.read_bytes())}
        binaries.update((record["cli_sha256"], record["helper_sha256"]))
        results["models"][name] = record
        for side, text in INPUTS.items():
            rows = {}
            for effect in effects:
                row = check(binary, helper, flags, effect, text)
                saved = old[side][name, effect]
                row["historical_pass"] = saved["status"] == "PASS"
                row["same_cli_bytes"] = saved["cli_stdout_sha256"] == row["cli"]["sha256"]
                rows[effect] = row
            record[side] = rows
            print(name, side, "failed", [e for e, r in rows.items() if not r["pass"]], flush=True)
    if len(binaries) != 10:
        raise ValueError("Repeated executable across ports")
    for side in INPUTS:
        rows = [row for model in results["models"].values() for row in model[side].values()]
        results["summary"][side] = {
            "cases": len(rows), "passed": sum(r["pass"] for r in rows),
            "historical_passed": sum(r["historical_pass"] for r in rows),
            "same_status": sum(r["historical_pass"] == r["pass"] for r in rows),
            "same_cli_bytes": sum(r["same_cli_bytes"] for r in rows),
        }
    diagnose(root, results)
    print(results["summary"])
    output.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    main(opts.directory.resolve(), opts.supplement, opts.output)
