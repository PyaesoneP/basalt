#!/usr/bin/env python3
"""The layers under src/next and src/models/<model>/next: act/ calls calc/, both read data/, and nothing calls back up.

Code in calc/ and data/ is calculation and data: it reaches no device, thread, lock, file, clock, random source or log,
neither in its own text nor through any header it includes.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAY_INCLUDE = {"data": {"data"}, "calc": {"data", "calc"}, "act": {"data", "calc", "act"}}
SOURCES = {".hpp", ".cpp", ".cuh", ".cu"}
EFFECT_HEADERS = {
    "cuda_runtime.h", "cuda.h", "cufft.h", "cublas_v2.h", "thread", "mutex", "shared_mutex", "atomic", "condition_variable",
    "future", "semaphore", "barrier", "latch", "stop_token", "chrono", "ctime", "time.h", "random", "fstream", "iostream",
    "filesystem", "cstdio", "stdio.h", "unistd.h", "fcntl.h", "csignal",
}
EFFECT_FILES = ("basalt/log.hpp", "basalt/platform/")
EFFECT_TEXT = re.compile(r"\bcuda[A-Z]\w*\s*\(|<<<|\bgetenv\s*\(|\bf?printf\s*\(|\bfopen\s*\(|\bthread_local\b|\bvolatile\b"
                         r"|^\s*(?:static|inline)\s+(?!const|inline|constexpr|_assert)[\w:<>,\s*&]+\s\w+\s*(?:=|;|\{\s*\}\s*;)", re.M)
INCLUDE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.M)


def strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def layer_of(path):
    """The layer folder a file under a `next` tree is in, or None."""
    parts = path.relative_to(ROOT).parts
    if "next" not in parts or parts[0] != "src":
        return None
    below = parts[parts.index("next") + 1:]
    return below[0] if len(below) > 1 else None


def resolve(name, frm):
    for base in (frm.parent, ROOT / "src", ROOT / "include"):
        if (base / name).is_file():
            return (base / name).resolve()
    return None


def effects(path, seen):
    """The effect headers `path` reaches, each with the chain of files that leads to it."""
    if path in seen:
        return []
    seen.add(path)
    found = []
    for quoted, system in INCLUDE.findall(strip_comments(path.read_text())):
        if system in EFFECT_HEADERS or quoted.startswith(EFFECT_FILES):
            found.append([system or quoted])
        elif quoted and (to := resolve(quoted, path)):
            found += [[quoted] + chain for chain in effects(to, seen)]
    return found


def check(path):
    layer, bad = layer_of(path), []
    text = strip_comments(path.read_text())
    if layer not in MAY_INCLUDE:
        return [f"lies outside data/, calc/ and act/"]
    for quoted, _ in INCLUDE.findall(text):
        to = resolve(quoted, path) if quoted else None
        if to and (of := layer_of(to)) and of not in MAY_INCLUDE[layer]:
            bad.append(f"{layer}/ includes {of}/: {quoted}")
    if layer != "act":
        bad += [f"{layer}/ reaches {chain[-1]} through {' > '.join(chain)}" for chain in effects(path, set())]
        for hit in EFFECT_TEXT.finditer(text):
            bad.append(f"{layer}/ holds an effect or hidden state: {hit.group(0).strip()}")
    return bad


def main():
    files = [p for d in [ROOT / "src/next", *ROOT.glob("src/models/*/next")] for p in sorted(d.rglob("*")) if p.suffix in SOURCES]
    bad = [f"layers: {p.relative_to(ROOT)} {line}" for p in files for line in check(p)]
    if bad:
        print("\n".join(bad), "\nSee 'Code structure' in CONTRIBUTING.md.", file=sys.stderr, sep="")
        return 1
    print(f"layers: ok ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
