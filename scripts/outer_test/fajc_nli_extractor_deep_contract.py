#!/usr/bin/env python3
"""Read-only deep source inspection for the FAJC NLI extractor and auditor.

Run from the repository root. This script reads Python source only; it does not
read benchmark data, load models, call providers, or write files.
"""
from pathlib import Path
import ast
import sys

ROOT = Path.cwd()
EXTRACTOR = ROOT / "scripts" / "32_extract_fajc_nli_features_v1_2.py"
AUDITOR = ROOT / "scripts" / "33_audit_fajc_nli_features_v1_2.py"

EXTRACTOR_FUNCTIONS = {
    "parse_context",
    "inspect_source",
    "preflight",
    "normalize_label",
    "load_nli_model",
    "make_windows_for_record",
    "run_extraction",
    "build_parser",
    "main",
}
AUDITOR_FUNCTIONS = {
    "identity_record_id",
    "parse_context",
    "audit",
    "main",
}
IMPORTANT_CONSTANTS = {
    "INPUT_ARTIFACT",
    "EXPECTED_INPUT_SHA256",
    "MODEL_ID",
    "MODEL_REVISION",
    "FULL_OUTPUT",
    "SMOKE_OUTPUT",
    "FEATURE_CLASSES",
    "PASSAGE_WINDOW_TOKENS",
    "PASSAGE_WINDOW_OVERLAP_TOKENS",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_SMOKE_RECORDS",
    "DEFAULT_MAX_SEQ_LENGTH",
}


def read_tree(path: Path):
    if not path.is_file():
        print(f"ERROR: source file not found: {path}")
        return None, None
    source = path.read_text(encoding="utf-8")
    return source, ast.parse(source, filename=str(path))


def print_selected(path: Path, function_names: set[str], show_constants: bool = False):
    print("\n" + "=" * 100)
    print(f"SOURCE FILE: {path}")
    print("=" * 100)
    source, tree = read_tree(path)
    if source is None:
        return False

    print(f"Bytes: {path.stat().st_size:,}; lines: {len(source.splitlines())}")
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in function_names:
                found.add(node.name)
                code = ast.get_source_segment(source, node) or ""
                print(f"\n--- {type(node).__name__} {node.name} (lines {node.lineno}-{node.end_lineno}) ---")
                print(code)
        elif show_constants and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            selected = names & IMPORTANT_CONSTANTS
            if selected:
                print(f"\n--- constants at line {node.lineno}: {', '.join(sorted(selected))} ---")
                print(ast.get_source_segment(source, node))

    missing = function_names - found
    if missing:
        print("\nFunctions not found:", ", ".join(sorted(missing)))
    return True


def main() -> int:
    print("FAJC NLI EXTRACTOR — DEEP CONTRACT INSPECTION")
    print("Read-only: Python source only; no benchmark reads, no model calls, no files written")
    print(f"Working directory: {ROOT}")

    ok1 = print_selected(EXTRACTOR, EXTRACTOR_FUNCTIONS, show_constants=True)
    ok2 = print_selected(AUDITOR, AUDITOR_FUNCTIONS, show_constants=True)
    if not ok1 or not ok2:
        return 1
    print("\nInspection complete. No files were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
