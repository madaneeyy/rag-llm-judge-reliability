import ast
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
RUNNER_SOURCE = Path("scripts/33_run_fajc_verifier_development.py")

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


def load_string_assignment(path, variable):
    """Read a top-level literal string assignment without importing the runner."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if variable in names:
                value = ast.literal_eval(node.value)
                if not isinstance(value, str):
                    raise ValueError(f"{variable} is not a string constant")
                return value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == variable:
                value = ast.literal_eval(node.value)
                if not isinstance(value, str):
                    raise ValueError(f"{variable} is not a string constant")
                return value
    raise ValueError(f"Could not find a literal assignment for {variable} in {path}")


def read_judgments(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("record_type") == "fajc_verifier_judgment":
                rows.append((line_no, record))
    return rows


def main():
    print("=" * 90)
    print("FAJC DEVELOPMENT MATRIX — JOINT THREE-JUDGE AUDIT (v2)")
    print("Read-only: no model calls and no files written")
    print("=" * 90)

    check(DEV.is_file(), f"Frozen development artifact exists: {DEV}")
    if not DEV.is_file():
        raise SystemExit(1)
    check(RUNNER_SOURCE.is_file(), f"Frozen verifier runner source exists: {RUNNER_SOURCE}")
    if not RUNNER_SOURCE.is_file():
        raise SystemExit(1)

    try:
        con_instruction = load_string_assignment(RUNNER_SOURCE, "CON_INSTRUCTION")
    except Exception as exc:
        check(False, f"Read frozen CON instruction from runner source: {exc}")
        raise SystemExit(1)

    check(
        len(con_instruction) == 1519,
        f"Frozen CON instruction loaded (length={len(con_instruction)} chars)",
    )

    dev_hash = sha256_file(DEV)
    check(dev_hash == EXPECTED_DEV_SHA, f"Frozen development source hash: {dev_hash}")

    df = pd.read_parquet(DEV)
    required_columns = {
        "outer_evaluation_fold", "query_id", "sentence_id",
        "fajc_partition", "router_target",
    }
    check(
        required_columns.issubset(df.columns),
        "Frozen dataset has required identity and partition columns",
    )
    if not required_columns.issubset(df.columns):
        print("Missing columns:", sorted(required_columns - set(df.columns)))
        raise SystemExit(1)

    dev = df[df["fajc_partition"].astype(str).str.lower() == "development"].copy()
    check(
        len(df) == 5408 and len(dev) == 3566,
        f"Source has 5408 rows and development partition has 3566 rows "
        f"(found {len(df)} and {len(dev)})",
    )

    dev_keys = [
        make_key(f, q, s)
        for f, q, s in zip(
            dev["outer_evaluation_fold"], dev["query_id"], dev["sentence_id"]
        )
    ]
    check(
        len(dev_keys) == len(set(dev_keys)),
        "Development partition has unique fold/query/sentence identities",
    )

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
    saved_prompts = {}

    for (judge, verifier), path in ARTIFACTS.items():
        print(f"\n--- {judge} / {verifier}: {path} ---")
        check(path.is_file(), "Artifact exists")
        if not path.is_file():
            continue

        try:
            records = read_judgments(path)
        except Exception as exc:
            check(False, f"JSONL can be read: {exc}")
            continue

        expected_n, expected_prompt_version = EXPECTED[verifier]
        keys = []
        prompts = {}
        valid = True

        for line_no, record in records:
            if record.get("status") != "success":
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: status is not success")
            if str(record.get("verifier", "")).upper() != verifier:
                valid = False
                issues.append(f"{judge}/{verifier} line {line_no}: verifier mismatch")
            if record.get("prompt_version") != expected_prompt_version:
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
                prompts[key] = exact_prompt
                forbidden = (
                    "router_target", "gold_factuality", "gold_fine_grained_factuality",
                    "fajc_partition", "outer_evaluation_fold",
                )
                if any(term in exact_prompt for term in forbidden):
                    valid = False
                    issues.append(
                        f"{judge}/{verifier} line {line_no}: forbidden metadata in saved prompt"
                    )

        key_counts = Counter(keys)
        key_set = set(keys)
        check(
            valid,
            "Judgment status, verdicts, rationales, prompt versions and schemas are valid",
        )
        check(
            len(records) == expected_n and len(key_set) == expected_n,
            f"{expected_n} successful records with unique sentence identities",
        )
        check(not any(count > 1 for count in key_counts.values()), "No duplicate sentence identities")
        check(
            all(all(part != "" for part in key) for key in keys),
            "Every judgment has a complete identity key",
        )
        check(
            key_set == targets[verifier],
            "Sentence identities exactly match frozen development targets",
        )

        if key_set != targets[verifier]:
            print("  Missing keys (first 5):", sorted(targets[verifier] - key_set)[:5])
            print("  Unexpected keys (first 5):", sorted(key_set - targets[verifier])[:5])

        loaded_keys[(judge, verifier)] = key_set
        saved_prompts[(judge, verifier)] = prompts
        print("  Record folds:", dict(Counter(k[0] for k in keys)))
        print("  Verdict counts:", dict(Counter(r.get("verdict") for _, r in records)))
        print("  Records with exact saved prompt:", len(prompts))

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
        check(
            same_keys,
            f"{verifier}: Qwen, Gemini and Groq have identical sentence identities",
        )

        gemini = saved_prompts.get(("Gemini", verifier), {})
        groq = saved_prompts.get(("Groq", verifier), {})
        hosted_shared = set(gemini) & set(groq)
        hosted_mismatches = [k for k in hosted_shared if gemini[k] != groq[k]]
        check(
            len(hosted_shared) == EXPECTED[verifier][0] and not hosted_mismatches,
            f"{verifier}: Gemini/Groq exact saved prompts match on all "
            f"{EXPECTED[verifier][0]} rows",
        )

        qwen = saved_prompts.get(("Qwen", verifier), {})
        if verifier == "CON" and qwen:
            # Qwen stores the user-side task text in exact_prompt. Hosted runners
            # store system instruction + two newlines + that same task text.
            expected_prefix = con_instruction + "\n\n"
            comparison_keys = set(qwen) & set(gemini) & set(groq)
            qwen_body_mismatches = []
            full_prompt_mismatches = []
            for key in comparison_keys:
                qwen_body = qwen[key]
                gemini_full = gemini[key]
                groq_full = groq[key]
                if not gemini_full.startswith(expected_prefix) or not groq_full.startswith(expected_prefix):
                    full_prompt_mismatches.append(key)
                    continue
                expected_full = expected_prefix + qwen_body
                if gemini_full != expected_full or groq_full != expected_full:
                    qwen_body_mismatches.append(key)
            check(
                len(comparison_keys) == EXPECTED[verifier][0]
                and not full_prompt_mismatches
                and not qwen_body_mismatches,
                "CON: Qwen task text exactly matches Gemini/Groq prompt bodies after "
                "accounting for the hosted system-instruction prefix",
            )
            if full_prompt_mismatches:
                print("  Hosted prompt missing expected CON instruction prefix (first 5):",
                      full_prompt_mismatches[:5])
            if qwen_body_mismatches:
                print("  Qwen task-body mismatches (first 5):", qwen_body_mismatches[:5])
        elif verifier == "ANI":
            print(
                "  [NOTE] ANI: Qwen artifact does not store the exact prompt or input fields; "
                "Qwen ANI prompt-text equivalence cannot be verified from this artifact."
            )
        else:
            print(f"  [NOTE] {verifier}: no Qwen exact task text available for comparison.")

    print("\n" + "=" * 90)
    if issues:
        print(f"JOINT AUDIT FAIL: {len(issues)} issue(s).")
        for issue in issues[:30]:
            print(" -", issue)
        raise SystemExit(1)

    print("JOINT AUDIT PASS: all six matrices match the frozen development targets.")
    print("Prompt caveat: Qwen ANI exact prompt text is not retained in the recovered artifact.")
    print("No files were written.")


if __name__ == "__main__":
    main()
