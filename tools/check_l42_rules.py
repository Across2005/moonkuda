#!/usr/bin/env python3
"""L42 Phase 5 anti-regression checks.

Rules:
1. Core/convergence code must not branch on arch strings or model_key prefixes.
   The legacy ModelSpec resolver (model_spec.mbt) and the qwen4exp feature leaf
   (qwen4_forward.mbt) are explicitly allowlisted migration surfaces.
2. Public structs in convergence modules must not gain architecture-specific
   fields; architecture semantics belong in ModelSpec feature nodes.
3. New model fixtures under tests/fixtures must ship a .spec.json sidecar.
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

ALLOW_ARCH_FILES = {
    "model_spec.mbt",     # legacy resolver table (migration compatibility)
    "qwen4_forward.mbt",  # qwen4exp feature leaf guard
}

FILE_READ_THROTTLE = 8 * 1024 * 1024

FORBIDDEN = [
    (re.compile(r'\barch\s*[!=]=\s*"(?!")'), "arch string comparison"),
    (re.compile(r'\barch_id\s*[!=]=\s*"(?!")'), "arch_id string comparison"),
    (re.compile(r'model_key\s*\.\s*(?:has_prefix|starts_with)\s*\('),
     "model_key prefix check"),
    (re.compile(r'model_key\s*[!=]=\s*"(?!")'), "model_key string comparison"),
    (re.compile(r'has_prefix\s*\(\s*"(?:qwen|nanbeige|gemma|hy_v3|sage15|nb)'),
     "architecture key prefix literal"),
]

FIELD_GUARD_FILES = [
    "service.mbt",
    "server.mbt",
    "selfcheck.mbt",
    "selfcheck_nodes.mbt",
    "spec_capability.mbt",
    "exec_policy.mbt",
    "host_runner.mbt",
    "model_runner.mbt",
    "catalog.mbt",
    "catalog_load.mbt",
    "workbench.mbt",
    "weight_store.mbt",
]
BANNED_FIELD_TOKENS = (
    "qwen", "nanbeige", "gemma", "hy_v3", "hyv3", "ple", "hc_",
    "ssm_", "rope_", "indexer",
)
FIXTURE_DIR = ROOT / "tests" / "fixtures"
FIXTURE_NO_SPEC_ALLOW = {"test_small.bin"}


def strip_comment(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def main() -> int:
    violations = []
    scanned_files = 0
    scanned_lines = 0

    for path in sorted(SRC.rglob("*.mbt")):
        rel = path.relative_to(SRC).as_posix()
        if path.name.endswith("_test.mbt"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        scanned_files += 1
        lines = text.splitlines()
        scanned_lines += len(lines)
        if path.name in ALLOW_ARCH_FILES:
            continue
        for lineno, raw in enumerate(lines, 1):
            code = strip_comment(raw)
            for pattern, label in FORBIDDEN:
                if pattern.search(code):
                    violations.append(
                        f"{rel}:{lineno}: {label}: {raw.strip()}"
                    )

    for name in FIELD_GUARD_FILES:
        path = SRC / name
        if not path.exists():
            continue
        in_struct = False
        struct_name = ""
        for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            code = strip_comment(raw).strip()
            if code.startswith("pub struct ") or code.startswith("pub(all) struct "):
                in_struct = True
                struct_name = code
                continue
            if in_struct and code.startswith("}"):
                in_struct = False
                struct_name = ""
                continue
            if not in_struct:
                continue
            match = re.match(r'(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:', code)
            if not match:
                continue
            field = match.group(1)
            lower = field.lower()
            for token in BANNED_FIELD_TOKENS:
                if token in lower:
                    violations.append(
                        f"src/{name}:{lineno}: architecture-specific field "
                        f"'{field}' in {struct_name}"
                    )

    if FIXTURE_DIR.exists():
        for fixture in sorted(FIXTURE_DIR.glob("*.bin")):
            if fixture.name in FIXTURE_NO_SPEC_ALLOW:
                continue
            sidecar = fixture.with_name(fixture.name + ".spec.json")
            if not sidecar.exists():
                violations.append(
                    f"tests/fixtures/{fixture.name}: missing {sidecar.name} sidecar"
                )

    print(
        f"L42 RULES: scanned {scanned_files} source files / {scanned_lines} lines, "
        f"field-guard files={len(FIELD_GUARD_FILES)}, violations={len(violations)}"
    )
    for item in violations:
        print("L42 RULE VIOLATION: " + item)
    if violations:
        print("L42 RULES: FAIL")
        return 1
    print("L42 RULES: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
