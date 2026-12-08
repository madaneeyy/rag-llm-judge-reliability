"""Read-only contract inspection for FAJC outer-test verifier execution.

Run from the project root. Prints prompt/version metadata and selected source
functions from the existing development runners. Makes no API/model calls and
writes no project files. Does not print values of environment variables.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

ROOT = Path.cwd()
FILES = {
    "shared/local Qwen development runner": Path("scripts/33_run_fajc_verifier_development.py"),
    "hosted synchronous Gemini/Groq development runner": Path("scripts/35_run_fajc_hosted_verifier_development_sync.py"),
    "shared verifier specification": Path("scripts/fajc_verifiers.py"),
}

CONSTANT_NAMES = {
    "MODEL", "SEED", "TEMPERATURE", "TIMEOUT_SECONDS", "SCHEMA_VERSION",
    "ANI_PROMPT_VERSION", "CON_PROMPT_VERSION", "RESPONSE_SCHEMA", "PROMPTS",
    "ANI_INSTRUCTION", "CON_INSTRUCTION", "ANI_SYSTEM_INSTRUCTION", "CON_SYSTEM_INSTRUCTION",
    "VERIFIER_SPECS", "FORBIDDEN_GOLD_KEYS", "PROJECT_ROOT", "OUTPUT_ROOT",
    "DEVELOPMENT_ARTIFACT", "INPUT_ARTIFACT", "MODEL_ID", "BASE_URL",
}
FUNCTION_NAMES = {
    "format_user_input", "build_request_text", "assert_no_gold_payload",
    "call_qwen", "build_provider_prompt", "validate_decision", "call_groq",
    "call_gemini", "append_jsonl", "load_completed", "existing_success_keys",
    "output_paths", "run_verifier", "run", "main", "format_verifier_input",
    "get_verifier_spec",
}
MAX_FUNCTION_LINES = 95


def target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.add(node.name)
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            for sub in ast.walk(target):
                if isinstance(sub, ast.Name):
                    names.add(sub.id)
    return names


def redact_source(src: str) -> str:
    # Source excerpts are authored code, but mask any obvious hard-coded credentials.
    lines = []
    for line in src.splitlines():
        low = line.lower()
        if any(k in low for k in ("api_key =", "api_key:", "token =", "secret =", "password =")):
            lines.append("<credential-like assignment redacted>")
        else:
            lines.append(line)
    return "\n".join(lines)


def print_env_var_names(tree: ast.AST, source: str) -> None:
    vars_found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"getenv", "get", "require"}:
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        vars_found.add(node.args[0].value)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            if isinstance(node.value.value, ast.Name) and node.value.value.id == "os" and node.value.attr == "environ":
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    vars_found.add(node.slice.value)
    if vars_found:
        print("Environment variable names referenced (values not read/printed):", ", ".join(sorted(vars_found)))


def main() -> int:
    print("=" * 98)
    print("FAJC HELD-OUT VERIFIER CONTRACT INSPECTION")
    print("Read-only source inspection; no model/API calls; no file writes; no environment values printed")
    print("Working directory:", ROOT)
    print("=" * 98)

    for label, path in FILES.items():
        print("\n" + "=" * 98)
        print(f"SOURCE: {label}")
        print("PATH:", path.resolve())
        print("=" * 98)
        if not path.is_file():
            print("NOT FOUND")
            continue

        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        lines = source.splitlines()
        print(f"Bytes: {path.stat().st_size:,}; lines: {len(lines):,}")
        print_env_var_names(tree, source)

        # Print selected non-secret constants, with prompt content summarized by length/hash.
        print("\n--- Selected top-level constants ---")
        printed = set()
        for node in tree.body:
            names = target_names(node)
            matching = names & CONSTANT_NAMES
            if not matching:
                continue
            for name in sorted(matching):
                if name in printed:
                    continue
                printed.add(name)
                try:
                    value = ast.literal_eval(node.value) if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
                except Exception:
                    value = None
                if name in {"ANI_INSTRUCTION", "CON_INSTRUCTION", "ANI_SYSTEM_INSTRUCTION", "CON_SYSTEM_INSTRUCTION"}:
                    if isinstance(value, str):
                        import hashlib
                        print(f"{name}: chars={len(value)} sha256={hashlib.sha256(value.encode('utf-8')).hexdigest()}")
                        print("  beginning:", repr(value[:180]))
                        print("  ending:", repr(value[-160:]))
                    else:
                        print(f"{name}: expression-defined at line {node.lineno}")
                elif name in {"RESPONSE_SCHEMA", "PROMPTS", "VERIFIER_SPECS", "FORBIDDEN_GOLD_KEYS"}:
                    if value is not None:
                        rendered = repr(value)
                        print(f"{name}: {rendered[:1800]}" + (" ... <truncated>" if len(rendered) > 1800 else ""))
                    else:
                        print(f"{name}: expression-defined at line {node.lineno}")
                elif value is not None:
                    rendered = repr(value)
                    print(f"{name}: {rendered[:500]}" + (" ... <truncated>" if len(rendered) > 500 else ""))
                else:
                    # Print only the assignment syntax for non-literal configuration.
                    snippet = ast.get_source_segment(source, node) or "<source unavailable>"
                    print(f"{name}: {snippet[:500]}")

        print("\n--- Selected functions (implementation excerpts) ---")
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name not in FUNCTION_NAMES:
                continue
            segment = ast.get_source_segment(source, node) or "<source unavailable>"
            segment = redact_source(segment)
            segment_lines = segment.splitlines()
            print(f"\n### {node.name} (line {node.lineno}, {len(segment_lines)} lines)")
            if len(segment_lines) <= MAX_FUNCTION_LINES:
                print("\n".join(segment_lines))
            else:
                head_n = 65
                tail_n = MAX_FUNCTION_LINES - head_n - 3
                print("\n".join(segment_lines[:head_n]))
                print("    ... <middle omitted to keep output manageable> ...")
                print("\n".join(segment_lines[-tail_n:]))

    print("\n" + "=" * 98)
    print("Inspection complete. No model/API calls; no output files written.")
    print("=" * 98)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
