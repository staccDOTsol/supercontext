"""Select immutable public inputs. Only the explicit fetch command uses the network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LECORE = "AnOversizedMooseWithSocks/leCore"
ARMS = {
    "aug14": "2aa184b93a3dd5b4deab96542f1561cbe6309d22",
    "aug15": "f6495281796c9dc287e915f22a89cd9d7e111acb",
    "dec21": "060057450573c0dd9c7daade31d256a7eb0185f0",
}
SOURCES = {
    "ttfx": ("omacom/ttfx", "6e24dac78e3011d89bd7ff24d1ad91dd89e11d8a"),
    "terminaltexteffects": ("ChrisBuilds/terminaltexteffects", "7a91dd9ca6ee0c4f4b1484efee0ecac1bb84104e"),
    "ttfx-zoo": ("staccDOTsol/ttfx-zoo", "d8455ffff44c097fd0cd7786fd7a59692a04bb61"),
}
LOCK = HERE / "sha256.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True, timeout=120,
                                   env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).strip()


def fetch(refs, lock):
    for name, (repo, rev) in SOURCES.items():
        dest = refs / name
        if not dest.exists():
            dest.mkdir(parents=True)
            git(dest, "init", "-q")
            git(dest, "remote", "add", "origin", f"https://github.com/{repo}.git")
            if name == "terminaltexteffects":
                git(dest, "config", "remote.origin.promisor", "true")
                git(dest, "config", "remote.origin.partialclonefilter", "blob:none")
                git(dest, "sparse-checkout", "set", "--no-cone", "*.py", "/LICENSE", "/pyproject.toml")
            git(dest, "fetch", "--no-tags", "--depth", "1", "origin", rev)
            git(dest, "checkout", "-q", "--detach", "FETCH_HEAD")
    for path, expected in lock["modules"].items():
        dest = refs / path
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{LECORE}/{path}", timeout=30) as resp:
            data = resp.read(500_001)
        if digest(data) != expected:
            raise ValueError(f"Unexpected upstream bytes for {path}")
        dest.write_bytes(data)


def inventory(refs):
    out = {"modules": {}, "historical": {}, "workload": {}}
    for rev in ARMS.values():
        for f in sorted((refs / rev).rglob("*.py")):
            out["modules"][f.relative_to(refs).as_posix()] = digest(f.read_bytes())
    for path in ("adversarial_bench.py", "cost_bench.py", "results/adversarial_k8.json",
                 "results/adversarial_k20.json"):
        out["historical"][path] = digest((REPO / path).read_bytes())
    for name, (_, rev) in SOURCES.items():
        folder = refs / name
        if git(folder, "rev-parse", "HEAD") != rev or git(folder, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError(f"Unexpected commit or edits in {name}")
        if name == "terminaltexteffects":
            paths = sorted(folder.rglob("*.py"))
            if len(paths) != 144:
                raise ValueError("Expected the complete 144-file Python corpus")
        elif name == "ttfx":
            paths = [folder / f for f in ("plan.md", "Cargo.lock", "tools/tests/bench_full.py")]
        else:
            paths = [p for d in sorted((folder / "alternates").iterdir())
                     for p in (d / "LEDGER.jsonl", d / "RUN.log", d / "port/Cargo.lock")]
        for path in paths:
            out["workload"][path.relative_to(refs).as_posix()] = digest(path.read_bytes())
    return out


def verify(root):
    lock = json.loads(LOCK.read_text())
    if inventory(root / "refs") != lock:
        raise ValueError("Source manifest mismatch")
    return digest(LOCK.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "verify"])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    if args.action == "fetch":
        fetch(args.directory / "refs", json.loads(LOCK.read_text()))
    print(verify(args.directory))
