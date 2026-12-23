"""Upstream parity inputs with literal argv and strict validation of both exits."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from render import CAP, limits
from sources import digest, verify, git

INPUTS = {
    "basic.txt": b"Hello, World!\nThis is ttfx.\nRust vs Python",
    "single.txt": b"x",
    "colored.txt": (b"\x1b[31mred\x1b[0m plain \x1b[1;32mboldgreen\x1b[0m\n"
                    b"\x1b[38;2;255;0;128mrgb\x1b[0m \x1b[48;5;42mbg8\x1b[0m\n"),
    "paragraph.txt": b"".join(b"The quick brown fox jumps over the lazy dog %d\n" % i for i in range(8)),
}


def invoke(cmd, data, env):
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.run(cmd, input=data, env=env, stdout=out, stderr=subprocess.PIPE,
                                  timeout=20, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return {"exit": None, "timeout": True}
        length = out.tell()
        out.seek(0)
        h = hashlib.file_digest(out, "sha256").hexdigest()
        return {"exit": proc.returncode, "bytes": length, "sha256": h}


def match(left, right):
    return (left["exit"] == right["exit"] == 0 and 0 < left["bytes"] < CAP
            and left["bytes"] == right["bytes"] and left["sha256"] == right["sha256"])


def main(root, output, cached=None):
    manifest = verify(root)
    folder = root / "refs/ttfx/tools/parity"
    rust = root / "binaries" / ("ttfx-qa" if cached else "ttfx")
    if cached:
        qa = root / "refs/ttfx-qa"
        if git(qa, "rev-parse", "HEAD") != "921bd551c308c235e01c5867f0199efe0691c271" or git(qa, "status", "--porcelain"):
            raise ValueError("Incorrect TTFX QA tree")
        for file in ("cases.txt", "dump.py", "shim.py"):
            rel = "HEAD:tools/parity/" + file
            if git(qa, "rev-parse", rel) != git(root / "refs/ttfx", "rev-parse", rel):
                raise ValueError("Parity fixtures differ")
    env = {"PATH": os.defpath, "HOME": str(root), "COLUMNS": "80", "LINES": "24",
           "PYTHONPATH": str(root / "refs/terminaltexteffects"), "PYTHONHASHSEED": "0",
           "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"}
    cases = [line.split("|") for line in (folder / "cases.txt").read_text().splitlines()
             if line and not line.startswith("#")]
    if len(cases) != 177:
        raise ValueError("Wrong case count")
    result = {"manifest_sha256": manifest, "python": platform.python_version(),
              "binary_sha256": digest(rust.read_bytes()), "frame_cap": 400,
              "input_sha256": {key: digest(v) for key, v in INPUTS.items()},
              "alternate_probe": {}, "cases": []}
    if cached:
        history = json.loads(cached.read_bytes())
        if any(history[k] != result[k] for k in ("manifest_sha256", "frame_cap", "input_sha256", "python")):
            raise ValueError("Incompatible cached references")
        result["cached_reference_sha256"] = digest(cached.read_bytes())
    for port in ([] if cached else sorted((root / "refs/ttfx-zoo/alternates").iterdir())):
        cmd = [root / "binaries" / port.name, "--seed", "42", "--parity-dump", "--max-frames", "400", "wipe"]
        result["alternate_probe"][port.name] = invoke(cmd, INPUTS["single.txt"], env)
    for i, (name, filename, flags) in enumerate(cases):
        if i % 25 == 0:
            print("Case", i + 1, flush=True)
        for seed in ("42", "1337"):
            args = ["--max-frames", "400", *flags.split()]
            if cached:
                old = history["cases"][len(result["cases"])]
                if old["name"] != name or old["seed"] != int(seed):
                    raise ValueError("Cached reference order mismatch")
                py = old["python"]
            else:
                py = invoke([sys.executable, "-B", folder / "dump.py", "--seed", seed, *args], INPUTS[filename], env)
            rs = invoke([rust, "--seed", seed, "--parity-dump", *args], INPUTS[filename], env)
            result["cases"].append({"name": name, "seed": int(seed), "python": py, "ttfx": rs,
                                    "match": match(py, rs)})
    result["matches"] = sum(t["match"] for t in result["cases"])
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["matches"], "of", len(result["cases"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cached", type=Path, help="Compare October TTFX to an existing Python reference run")
    args = parser.parse_args()
    main(args.directory.resolve(), args.output, args.cached)
