from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    "site-packages", ".pytest_cache", ".mypy_cache",
}
SOURCE_SUFFIXES = {
    ".parquet", ".csv", ".json", ".jsonl", ".feather", ".pkl", ".pickle",
}
SOURCE_WORDS = (
    "memerag", "benchmark", "source", "query", "sentence", "dataset",
    "corpus", "outer_test", "test_set", "evaluation_data", "full_data",
    "factuality", "gold_label",
)
SCRIPT_WORDS = ("fajc", "nli", "outer", "router", "baseline", "heldout", "held_out")


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def safe_files(folder: Path, root: Path):
    if not folder.exists():
        print(f"  NOT FOUND: {rel(folder, root)}")
        return
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    if not paths:
        print("  (no files)")
        return
    for p in paths[:200]:
        print(f"  {rel(p, root)} | {p.stat().st_size:,} bytes")
    if len(paths) > 200:
        print(f"  ... {len(paths) - 200} additional files omitted")


def main():
    root = Path.cwd().resolve()
    print("=" * 94)
    print("FAJC HELD-OUT PREFLIGHT — INPUT / POLICY INVENTORY")
    print("Read-only: no model calls, no labels read for analysis, no files written")
    print("=" * 94)
    print(f"Working directory: {root}")

    if not (root / "scripts").is_dir() or not (root / "experiments").is_dir():
        print("ERROR: Run this script from the project root (containing scripts/ and experiments/).")
        raise SystemExit(2)

    print("\n--- 1. FROZEN ROUTER / CALIBRATION ARTIFACTS ---")
    for relative in (
        Path("experiments/runs/fajc_rag/router_v1_2_nli"),
        Path("experiments/runs/fajc_rag/router_v1_2_nli_calibration_policy"),
    ):
        print(f"\n{relative}:")
        safe_files(root / relative, root)

    print("\n--- 2. RELEVANT PROJECT SCRIPTS ---")
    script_root = root / "scripts"
    scripts = sorted(
        p for p in script_root.rglob("*.py")
        if not any(part.lower() in SKIP_DIRS for part in p.parts)
        and any(word in p.name.lower() for word in SCRIPT_WORDS)
    )
    if not scripts:
        print("  No matching Python scripts found.")
    for p in scripts:
        print(f"  {rel(p, root)} | {p.stat().st_size:,} bytes")

    print("\n--- 3. POTENTIAL SOURCE / BENCHMARK DATA FILES ---")
    candidates = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(part.lower() in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        low_name = p.name.lower()
        low_path = str(p).lower()
        if "experiments/runs/baseline" in low_path.replace("\\", "/"):
            continue
        if "verifier_development" in low_path or "router_v1_2_nli" in low_path:
            continue
        if any(word in low_name for word in SOURCE_WORDS):
            candidates.append(p)

    candidates = sorted(set(candidates))
    if not candidates:
        print("  No source candidates found by filename. We may need to inspect data/config paths in scripts.")
    for p in candidates[:250]:
        print(f"  {rel(p, root)} | {p.stat().st_size:,} bytes")
    if len(candidates) > 250:
        print(f"  ... {len(candidates) - 250} additional candidate files omitted")

    print("\n--- 4. TOP-LEVEL FAJC RUN ARTIFACTS ---")
    fajc_root = root / "experiments/runs/fajc_rag"
    if fajc_root.exists():
        top = sorted(p for p in fajc_root.iterdir() if p.is_file())
        if top:
            for p in top:
                print(f"  {rel(p, root)} | {p.stat().st_size:,} bytes")
        else:
            print("  No files directly under experiments/runs/fajc_rag.")
    else:
        print("  FAJC run directory not found.")

    print("\nInventory complete. Nothing was written.")
    print("Share the output so we can identify the authoritative outer-test source and frozen policy artifacts.")


if __name__ == "__main__":
    main()
