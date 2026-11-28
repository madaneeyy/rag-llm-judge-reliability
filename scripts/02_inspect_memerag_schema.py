from __future__ import annotations

import json
from pathlib import Path
from pprint import pprint


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "memerag"


def load_first_records(path: Path, n: int = 2):
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            records.append(json.loads(line))

            if len(records) >= n:
                break

    return records


def inspect_object(obj, prefix="root", depth=0, max_depth=3):
    if depth > max_depth:
        return

    if isinstance(obj, dict):
        print(
            f"{prefix}: dict with keys = "
            f"{list(obj.keys())}"
        )

        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                inspect_object(
                    value,
                    prefix=f"{prefix}.{key}",
                    depth=depth + 1,
                    max_depth=max_depth,
                )
            else:
                print(
                    f"{prefix}.{key}: "
                    f"type={type(value).__name__}, "
                    f"value={repr(value)[:200]}"
                )

    elif isinstance(obj, list):
        print(
            f"{prefix}: list(length={len(obj)})"
        )

        if obj:
            inspect_object(
                obj[0],
                prefix=f"{prefix}[0]",
                depth=depth + 1,
                max_depth=max_depth,
            )

    else:
        print(
            f"{prefix}: "
            f"type={type(obj).__name__}, "
            f"value={repr(obj)[:200]}"
        )


def inspect_file(filename: str):
    path = DATA_DIR / filename

    print("=" * 80)
    print(f"FILE: {filename}")
    print(f"PATH: {path}")
    print("=" * 80)

    if not path.exists():
        print("ERROR: file does not exist")
        return

    records = load_first_records(path, n=2)

    print(f"Loaded first {len(records)} non-empty records.")
    print()

    for i, record in enumerate(records):
        print("-" * 80)
        print(f"RECORD {i}")
        print("-" * 80)

        inspect_object(record)

        print()
        print("RAW RECORD:")
        pprint(record, sort_dicts=False, width=120)
        print()


def main():
    inspect_file("en.jsonl")
    inspect_file("en_majority.jsonl")


if __name__ == "__main__":
    main()