import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DEV = Path(
    "experiments/runs/fajc_rag/development/"
    "fajc_development_calibration.parquet"
)
BASE = Path("experiments/runs/fajc_rag/verifier_development")
RECOVERY = BASE / "recovered_kaggle_qwen_2026-10-03"

EXPECTED_DEV_SHA = (
    "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
)

ARTIFACTS = {
    ("Qwen", "ANI"): RECOVERY / "ani.jsonl",
    ("Qwen", "CON"): RECOVERY / "con_clean.jsonl",
    ("Gemini", "ANI"): BASE
        / "hosted_synchronous_restart/gemini_3_5_flash_lite/ani/development.jsonl",
    ("Gemini", "CON"): BASE
        / "hosted_synchronous_restart/gemini_3_5_flash_lite/con/development.jsonl",
    ("Groq", "ANI"): BASE
        / "hosted/groq_gpt_oss_120b/ani/development.jsonl",
    ("Groq", "CON"): BASE
        / "hosted/groq_gpt_oss_120b/con/development.jsonl",
}

EXPECTED = {
    "ANI": (640, "fajc-ani-v2-development"),
    "CON": (132, "fajc-con-v0-development"),
}

issues = []


def check(ok, label):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}")
    if not ok:
        issues.append(label)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(value):
    if value is None:
        return ""
    s = str(value).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def make_key(fold, query_id, sentence_id):
    return (norm(fold), norm(query_id), norm(sentence_id))


def main():
    print("=" * 90)
    print("FAJC DEVELOPMENT MATRIX — JOINT THREE-JUDGE AUDIT")
    print("Read-only: no model calls and no files written")
    print("=" * 90)

    check(DEV.is_file(), f"Frozen development artifact exists: {DEV}")
    if not DEV.is_file():
        print("\nRun this script from the project root, or adjust DEV to the correct path.")
        raise SystemExit(1)

    dev_hash = sha256_file(DEV)
    check(dev_hash == EXPECTED_DEV_SHA, f"Frozen development source hash: {dev_hash}")

    df = pd.read_parquet(DEV)
    required_columns = {
        "outer_evaluation_fold", "query_id", "sentence_id",
        "fajc_partition", "router_target",
    }
    check(required_columns.issubset(df.columns), "Frozen dataset has required identity and partition columns")
    if not required_columns.issubset(df.columns):
        print("Missing columns:", sorted(required_columns - set(df.columns)))
        raise SystemExit(1)

    dev = df[df["fajc_partition"].astype(str).str.lower() == "development"].copy()
    check(
        len(df) == 5408 and len(dev) == 3566,
        f"Source has 5408 rows and development partition has 3566 rows (found {len(df)} and {len(dev)})",
    )

    dev_keys = [
        make_key(f, q, s)
        for f, q, s in zip(
            dev["outer_evaluation_fold"], dev["query_id"], dev["sentence_id"]
        )
    ]
    check(len(dev_keys) == len(set(dev_keys)), "Development partition has unique fold/query/sentence identities")

    targets = {}
    for verifier, (expected_n, _) in EXPECTED.items():
        subset = dev[dev["router_target"].astype(str).str.upper() == verifier]
        keys = {
            make_key(f, q, s)
            for f, q, s in zip(
                subset["outer_evaluation_fold"], subset["query_id"], subset["sentence_id"]
            )
        }
        targets[verifier] = keys
        check(
            len(subset) == expected_n and len(keys) == expected_n,
            f"Frozen development target {verifier}: {expected_n} unique rows",
        )

    loaded_keys = {}
    prompt_hashes = {}

    for (judge, verifier), path in ARTIFACTS.items():
        print(f"\n--- {judge} / {verifier}: {path} ---")
        check(path.is_file(), "Artifact exists")
        if not path.is_file():
            continue

        records = []
        try:
            with path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("record_type") == "fajc_verifier_judgment":
                        records.append((line_no, row))
        except Exception as exc:
            check(False, f"JSONL can be read: {exc}")
            continue

        expected_n, expected_prompt = EXPECTED[verifier]
        keys = []
        exact_prompt_hashes = {}
        valid = True

        for line_no, record in records:
            if record.get("status") != "success":
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: status is not success")
            if str(record.get("verifier", "")).upper() != verifier:
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: verifier mismatch")
            if record.get("prompt_version") != expected_prompt:
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: prompt version mismatch")
            if record.get("schema_version") != "fajc-verifier-schema-v1":
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: schema version mismatch")
            if record.get("verdict") not in {"Supported", "Not Supported"}:
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: invalid verdict")
            if not isinstance(record.get("rationale"), str) or not record["rationale"].strip():
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: empty rationale")

            key = make_key(
                record.get("outer_evaluation_fold"),
                record.get("query_id"),
                record.get("sentence_id"),
            )
            keys.append(key)

            input_data = record.get("input") or {}
            exact_prompt = input_data.get("exact_prompt")
            if isinstance(exact_prompt, str):
                exact_prompt_hashes[key] = hashlib.sha256(exact_prompt.encode("utf-8")).hexdigest()
                forbidden = (
                    "router_target", "gold_factuality", "gold_fine_grained_factuality",
                    "fajc_partition", "outer_evaluation_fold",
                )
                if any(term in exact_prompt for term in forbidden):
                    valid = False
                    issues.append(f"{judge}/{verifier} line {line_no}: forbidden metadata in saved prompt")

        key_counts = Counter(keys)
        key_set = set(keys)
        check(valid, "Judgment status, verdicts, rationales, prompt versions and schemas are valid")
        check(
            len(records) == expected_n and len(key_set) == expected_n,
            f"{expected_n} successful records with unique sentence identities",
        )
        check(not any(count > 1 for count in key_counts.values()), "No duplicate sentence identities")
        check(all(all(part != "" for part in key) for key in keys), "Every judgment has a complete identity key")
        check(key_set == targets[verifier], "Sentence identities exactly match frozen development targets")

        if key_set != targets[verifier]:
            print("  Missing keys (first 5):", sorted(targets[verifier] - key_set)[:5])
            print("  Unexpected keys (first 5):", sorted(key_set - targets[verifier])[:5])

        loaded_keys[(judge, verifier)] = key_set
        prompt_hashes[(judge, verifier)] = exact_prompt_hashes
        print("  Record folds:", dict(Counter(k[0] for k in keys)))
        print("  Verdict counts:", dict(Counter(r.get("verdict") for _, r in records)))
        print("  Records with exact saved prompt:", len(exact_prompt_hashes))

    print("\n--- CROSS-JUDGE COMPARISONS ---")
    for verifier in ("ANI", "CON"):
        all_present = all(
            (judge, verifier) in loaded_keys for judge in ("Qwen", "Gemini", "Groq")
        )
        if all_present:
            sets = [loaded_keys[(judge, verifier)] for judge in ("Qwen", "Gemini", "Groq")]
            same_keys = all(s == sets[0] for s in sets[1:])
        else:
            same_keys = False
        check(same_keys, f"{verifier}: Qwen, Gemini and Groq have identical sentence identities")

        gemini_hashes = prompt_hashes.get(("Gemini", verifier), {})
        groq_hashes = prompt_hashes.get(("Groq", verifier), {})
        shared = set(gemini_hashes) & set(groq_hashes)
        mismatches = [k for k in shared if gemini_hashes[k] != groq_hashes[k]]
        check(
            len(shared) == EXPECTED[verifier][0] and not mismatches,
            f"{verifier}: Gemini/Groq saved prompts match on all {EXPECTED[verifier][0]} rows",
        )

        qwen_hashes = prompt_hashes.get(("Qwen", verifier), {})
        if qwen_hashes:
            qwen_shared = set(qwen_hashes) & set(gemini_hashes)
            qwen_mismatches = [k for k in qwen_shared if qwen_hashes[k] != gemini_hashes[k]]
            check(not qwen_mismatches, f"{verifier}: Qwen saved prompts match Gemini where available")
        else:
            print(f"  [NOTE] {verifier}: Qwen artifact does not store exact prompt text.")

    print("\n" + "=" * 90)
    if issues:
        print(f"JOINT AUDIT FAIL: {len(issues)} issue(s).")
        for issue in issues[:30]:
            print(" -", issue)
        raise SystemExit(1)

    print("JOINT AUDIT PASS: all six matrices match the frozen development targets.")
    print("No files were written.")


if __name__ == "__main__":
    main()
