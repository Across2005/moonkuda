#!/usr/bin/env python3
"""Probe a MoonBit engine project layout without running any build.

Usage: python3 build_probe.py <project_dir>
Prints: module info, package layout, artifact path, root-level .mbt count,
test fixtures, large files, and likely harness commands.
"""
import os
import sys
import re
from pathlib import Path


def read_text(p):
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def main():
    if len(sys.argv) < 2:
        print("usage: build_probe.py <project_dir>")
        return 2
    root = Path(sys.argv[1]).resolve()
    if not root.is_dir():
        print("not a directory:", root)
        return 2

    print("=== PROJECT ===", root)
    mod = root / "moon.mod"
    if mod.exists():
        name = re.search(r'name\s*=\s*"([^"]+)"', read_text(mod))
        print("module:", name.group(1) if name else "(unknown)")

    pkgs = sorted(root.rglob("moon.pkg"))
    print("packages:", len(pkgs))
    for p in pkgs:
        rel = p.relative_to(root).as_posix()
        exe = "executable" if "pkgtype" in read_text(p) and "executable" in read_text(p) else "lib/stub"
        print(f"  - {rel} [{exe}]")

    root_mbt = sorted(root.glob("*.mbt"))
    src_mbt = sorted((root / "src").glob("*.mbt")) if (root / "src").is_dir() else []
    print(f"root .mbt: {len(root_mbt)} (want 0), src .mbt: {len(src_mbt)}")
    for p in root_mbt:
        print("  ROOT-EXPOSED:", p.name)

    # artifact path: build/<pkg-dir-name>/<pkg-dir-name>.exe
    for p in pkgs:
        txt = read_text(p)
        if "executable" in txt:
            d = p.parent
            if d == root:
                art = root / "_build/native/debug/build" / (root.name + ".exe")
            else:
                art = root / "_build/native/debug/build" / d.name / (d.name + ".exe")
            print("artifact (expected):", art.relative_to(root).as_posix())

    fixtures = sorted((root / "tests").rglob("*")) if (root / "tests").is_dir() else []
    print("test fixtures:", [f.relative_to(root).as_posix() for f in fixtures if f.is_file()][:20])

    large = []
    for p in root.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "_build" in p.parts:
            continue
        try:
            s = p.stat().st_size
        except OSError:
            continue
        if s > 10 * 1024 * 1024:
            large.append((s, p.relative_to(root).as_posix()))
    large.sort(reverse=True)
    print("large files >10MB:", len(large))
    for s, rel in large[:10]:
        print(f"  {s/1e9:.2f} GB  {rel}")

    # harness hints from main.mbt command strings
    main_src = ""
    for p in (root / "src").glob("main.mbt") if (root / "src").is_dir() else [root / "main.mbt"]:
        main_src += read_text(p)
    cmds = sorted(set(re.findall(r'cmd\s*==\s*"([a-z0-9_]+)"', main_src)))
    print("CLI harness commands:", cmds)

    ignore = read_text(root / ".gitignore")
    for ext in ("*.gguf", "*.bin"):
        print(f"gitignore {ext}:", "yes" if ext in ignore else "NO")
    return 0


if __name__ == "__main__":
    sys.exit(main())
