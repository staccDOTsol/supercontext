"""Offline TTFX CLI audit. Bounded children, no edits to the six Rust trees."""
import argparse
import collections
import decimal
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sources import digest, verify

TEXT = b"TTFX replay"
SGR = re.compile(rb"\x1b\[([0-9;]+)m")
CSI = re.compile(rb"\x1b\[[?0-9;]*[a-zA-Z]|\x1b[78]")
CAP = 64 * 1024 * 1024


def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (CAP, CAP))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def consecutive_frames(raw):
    """Non-TTY builds can concatenate fixed-width frames without cursor controls."""
    plain = CSI.sub(b"", raw)
    width = len(TEXT)
    return (len(plain) >= 2 * width and len(plain) % width == 0 and plain.endswith(TEXT)
            and plain[:width] != TEXT)


def probe(args, env):
    with tempfile.TemporaryFile() as out:
        t = time.perf_counter_ns()
        try:
            p = subprocess.run(args, input=TEXT, stdout=out, stderr=subprocess.PIPE,
                               env=env, timeout=14, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return {"pass": False, "timeout": True}
        ms = (time.perf_counter_ns() - t) / 1e6
        out.seek(0)
        # Stream the output. A cursor escape or an empty reset alone is insufficient.
        sha = hashlib.sha256()
        size = styles = breaks = 0
        glyph = False
        carry = b""
        while block := out.read(65536):
            sha.update(block)
            size += len(block)
            data = carry + block
            cut = data.rfind(b"\x1b", -80)
            if cut < 0:
                cut = len(data)
            carry = data[cut:]
            data = data[:cut]
            styles += sum(bool(m.strip(b"0;")) for m in SGR.findall(data))
            breaks += sum(data.count(mark) for mark in (b"\n", b"\x1b[2J", b"\x1b8", b"\x1b[H", b"\r"))
            if not glyph:
                glyph = bool(CSI.sub(b"", data).strip())
        styles += sum(bool(m.strip(b"0;")) for m in SGR.findall(carry))
        glyph |= bool(CSI.sub(b"", carry).strip())
        if breaks < 2 and styles >= 2 and size < 65536:
            out.seek(0)
            raw = out.read()
            if consecutive_frames(raw):
                breaks = len(CSI.sub(b"", raw)) // len(TEXT) - 1
        fallback = b"unknown effect" in p.stderr.lower()
        return {"pass": p.returncode == 0 and not fallback and glyph and styles >= 2 and breaks >= 2
                and size < CAP, "exit": p.returncode, "bytes": size, "nonreset_sgr": styles,
                "motion_markers": breaks, "visible": glyph, "fallback": fallback,
                "sha256": sha.hexdigest(), "ms": round(ms, 4)}


def historical(folder):
    rows = [json.loads(line, parse_float=decimal.Decimal)
            for line in (folder / "LEDGER.jsonl").read_text().splitlines()]
    log = (folder / "RUN.log").read_text()
    chunks = re.findall(r"(\d+) chunks indexed in ([.\d]+)s", log)
    return {"asks": len(rows), "usd": str(sum(r["usd"] for r in rows)),
            "prompt_tokens": sum(r["pt"] for r in rows), "completion_tokens": sum(r["ct"] for r in rows),
            "models": dict(collections.Counter(r["model"] for r in rows)),
            "last_log_kept": int(re.findall(r"(\d+) effects kept", log)[-1]),
            "reported_index_s": [float(t) for _, t in chunks],
            "reported_chunks": sorted({int(n) for n, _ in chunks})}


def main(root, output):
    manifest = verify(root)
    refs = root / "refs"
    source = refs / "terminaltexteffects"
    names = sorted(p.stem[7:] for p in (source / "terminaltexteffects/effects").glob("effect_*.py"))
    commands = [n.replace("_", "") for n in names]
    env = {"PATH": os.defpath, "PYTHONPATH": str(source), "COLUMNS": "100", "LINES": "30",
           "HOME": str(root), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "LC_ALL": "C"}
    reference = [str(root / "binaries/ttfx"), "--seed", "1"]
    help_text = subprocess.check_output(reference + ["--help"], env=env, text=True)
    menu = help_text.split("Commands:")[1].split("Options:")[0]
    if sorted(n for n in re.findall(r"^  (\w+) ", menu, re.M) if n != "help") != commands or len(names) != 37:
        raise ValueError("Python and Rust effect lists differ")
    result = {"manifest_sha256": manifest, "stdin": TEXT.decode(), "platform": platform.system(),
              "arch": platform.machine(), "python": platform.python_version(),
              "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(), "runs": {}}
    plans = {"ttfx": reference, "python": [sys.executable, "-B", "-m", "terminaltexteffects", "--seed", "1"]}
    for folder in sorted((refs / "ttfx-zoo/alternates").iterdir()):
        name = folder.name
        flags = (["--frame-delay", "0"] if "openai" in name else
                 ["--frame-rate", "10000"] if "fable" in name or "grok" in name else [])
        plans[name] = [str(root / "binaries" / name), *flags]
    seen = set()
    for name, args in plans.items():
        row = {"options": args[1:], "effects": {}, "filename_aliases": {}}
        if name != "python":
            binary = digest(Path(args[0]).read_bytes())
            if binary in seen:
                raise ValueError("Repeated binary across distinct manifests")
            seen.add(binary)
            row["binary_sha256"] = binary
        if name not in ("ttfx", "python"):
            row["historical"] = historical(refs / "ttfx-zoo/alternates" / name)
        for stem, command in zip(names, commands):
            flags = []
            if name in ("ttfx", "python"):
                flags = ["--frame-rate", "60" if command in ("matrix", "thunderstorm") else "0"]
            more = {"matrix": ["--rain-time", "1"], "thunderstorm": ["--storm-time", "1"]}
            after = more.get(command, []) if flags else []
            row["effects"][command] = probe([*args, *flags, command, *after], env)
            if stem != command and not flags:
                row["filename_aliases"][stem] = probe([*args, stem], env)
        row["official_pass"] = sum(r["pass"] for r in row["effects"].values())
        row["stem_pass"] = sum(row["filename_aliases"].get(s, row["effects"][c])["pass"]
                               for s, c in zip(names, commands)) if "historical" in row else None
        print(name, row["official_pass"], row["stem_pass"],
              [k for k, r in row["effects"].items() if not r["pass"]], flush=True)
        result["runs"][name] = row
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.directory.resolve(), a.output)
