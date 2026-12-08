"""Read-only source-code inspection for the FAJC NLI feature extractor/auditor.

Run from the root of the local rag-llm-judge-reliability repository.
This script only reads Python source files; it does not import or execute them,
read benchmark data, make model calls, or write files.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path.cwd()
TARGETS = [
    Path("scripts/32_extract_fajc_nli_features_v1_2.py"),
    Path("scripts/33_audit_fajc_nli_features_v1_2.py"),
]

KEYWORDS = (
    "source", "input", "output", "feature", "manifest", "label", "gold",
    "outer", "fold", "parquet", "model", "revision", "window", "token",
    "max_length", "stride", "overlap", "batch", "resume", "overwrite",
)


def get_target_names(node: ast.AST) -> list[str]:
    targets = []
    if isinstance(node, ast.Assign):
        nodes = node.targets
    elif isinstance(node, ast.AnnAssign):
        nodes = [node.target]
    else:
        nodes = []

    for target in nodes:
        if isinstance(target, ast.Name):
            targets.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            targets.extend(e.id for e in target.elts if isinstance(e, ast.Name))
    return targets


def expr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return expr_name(node.value) + "." + node.attr
    if isinstance(node, ast.Call):
        return expr_name(node.func)
    return ast.dump(node, include_attributes=False)[:100]


def print_context(lines: list[str], lineno: int, before: int = 2, after: int = 5) -> None:
    lo = max(1, lineno - before)
    hi = min(len(lines), lineno + after)
    for i in range(lo, hi + 1):
        print(f"  {i:4}: {lines[i - 1]}")


def inspect_file(path: Path) -> None:
    print("\n" + "=" * 100)
    print(f"SOURCE FILE: {path}")
    print("=" * 100)
    if not path.is_file():
        print("NOT FOUND")
        return

    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    print(f"Bytes: {path.stat().st_size:,}; lines: {len(lines):,}")

    print("\n--- Top-level functions/classes ---")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            args = ""
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = ast.unparse(node.args)
            print(f"  line {node.lineno}: {type(node).__name__} {node.name}({args})")

    print("\n--- Path/data/model-related constants ---")
    found_const = False
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        for name in get_target_names(node):
            lname = name.lower()
            if any(word in lname for word in KEYWORDS):
                try:
                    value = ast.literal_eval(node.value)
                    rendered = repr(value)
                except Exception:
                    rendered = ast.get_source_segment(source, node.value) or "<expression>"
                print(f"  line {node.lineno}: {name} = {rendered[:500]}")
                found_const = True
    if not found_const:
        print("  (No matching module-level constants detected.)")

    print("\n--- CLI/parser arguments ---")
    parser_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = expr_name(node.func)
        if fn.endswith("ArgumentParser") or fn.endswith("add_argument"):
            parser_calls.append(node)
    if not parser_calls:
        print("  No argparse ArgumentParser/add_argument calls detected.")
    for node in sorted(parser_calls, key=lambda n: n.lineno):
        segment = ast.get_source_segment(source, node) or expr_name(node.func)
        print(f"  line {node.lineno}: {segment.replace(chr(10), ' ')[:700]}")

    print("\n--- Relevant source locations (context only) ---")
    locations = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            lname = node.name.lower()
            if any(word in lname for word in (
                "main", "arg", "load", "read", "extract", "window", "token",
                "feature", "manifest", "audit", "write", "save", "hash",
                "source", "context", "candidate", "label", "validate",
            )):
                locations.append((node.lineno, node.name))
    printed = set()
    for lineno, name in sorted(locations):
        if lineno in printed:
            continue
        printed.add(lineno)
        print(f"\n  [{name}]")
        print_context(lines, lineno, before=0, after=2)

    print("\n--- Sensitive/important keyword locations ---")
    hits = []
    for i, line in enumerate(lines, 1):
        low = line.lower()
        if any(token in low for token in (
            "gold_factuality", "gold_fine_grained_factuality", "router_target",
            "outer_test", "to_parquet", "write_parquet", "read_parquet",
            "output_path", "input_path", "model_revision", "max_length",
            "stride", "overlap", "window_size", "truncation",
        )):
            hits.append((i, line.strip()))
    if not hits:
        print("  (No keyword matches.)")
    else:
        for lineno, line in hits[:100]:
            print(f"  {lineno}: {line[:300]}")
        if len(hits) > 100:
            print(f"  ... {len(hits) - 100} additional matches omitted")


def main() -> None:
    print("FAJC NLI EXTRACTOR CONTRACT INSPECTION")
    print("Read-only: source code only; no model calls; no data reads; no files written")
    print(f"Working directory: {ROOT}")
    for path in TARGETS:
        inspect_file(ROOT / path)
    print("\nInspection complete. No files were written.")


if __name__ == "__main__":
    main()
