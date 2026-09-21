
# PASTE THE COMPLETE CONTENT OF
# 16_run_qwen_baseline_hardened.py
# HERE, STARTING FROM:
#
# import hashlib
# import json
# import os
#
# and ending with the final line of the script.
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# QWEN3-8B OFFICIAL BASELINE — OUTER FOLD 1
# ============================================================

PROJECT = Path(
    "/kaggle/working/rag_llm_judge"
)

CANONICAL_PATH = (
    PROJECT
    / "data"
    / "processed"
    / "memerag_ext_canonical.parquet"
)

ASSIGNMENTS_PATH = (
    PROJECT
    / "splits"
    / "memerag_ext_nested_assignments.parquet"
)

PROMPT_DIR = (
    PROJECT
    / "src"
    / "prompts"
)

RUN_DIR = (
    PROJECT
    / "experiments"
    / "runs"
    / "baseline"
    / "local_qwen3_8b"
)

RUN_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FOLD CONFIGURATION
# ============================================================

# Default preserves the already-collected Fold 1 behavior.
# For the next fold, set QWEN_OUTER_FOLD in the Kaggle environment.
OUTER_FOLD = int(os.environ.get("QWEN_OUTER_FOLD", "1"))

EXPECTED_SENTENCE_ROWS_BY_FOLD = {
    0: 274,
    1: 277,
    2: 271,
    3: 261,
    4: 269,
}

if OUTER_FOLD not in EXPECTED_SENTENCE_ROWS_BY_FOLD:
    raise RuntimeError(
        f"QWEN_OUTER_FOLD must be one of {sorted(EXPECTED_SENTENCE_ROWS_BY_FOLD)}, "
        f"got {OUTER_FOLD}"
    )

EXPECTED_SENTENCE_ROWS = EXPECTED_SENTENCE_ROWS_BY_FOLD[OUTER_FOLD]
EXPECTED_QUERY_ROWS = 150


# ============================================================
# LOCKED MODEL CONFIGURATION
# ============================================================

OLLAMA_HOST = (
    "http://127.0.0.1:11434"
)

MODEL = "qwen3:8b"
JUDGE_ID = "local_qwen3_8b"

EXPECTED_OLLAMA_VERSION = "0.34.2"
EXPECTED_MODEL_ID = "500a1f067a9f"

SEED = 42
TEMPERATURE = 0
THINK = False

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 2.0
TIMEOUT_SECONDS = 180.0

# Sequential execution.
MIN_REQUEST_INTERVAL_SECONDS = 0.25


# ============================================================
# FROZEN INPUT HASHES
# ============================================================

EXPECTED_CANONICAL_SHA256 = (
    "8ff748cee9d31600c4ac003b014c7e36"
    "d85d083c8300650c9a1c9b7ca3853ad1"
)

EXPECTED_ASSIGNMENTS_SHA256 = (
    "a5691dcb56fc793bd6356c27ce766fdbc"
    "930456176771f20713e53ae45f39164"
)


# ============================================================
# FOLD-SPECIFIC OUTPUTS
# ============================================================

RUN_JSONL = (
    RUN_DIR
    / f"outer_fold_{OUTER_FOLD}.jsonl"
)

MANIFEST_PATH = (
    RUN_DIR
    / f"outer_fold_{OUTER_FOLD}_manifest.json"
)

ENVIRONMENT_PATH = (
    RUN_DIR
    / f"outer_fold_{OUTER_FOLD}_environment.json"
)

RUN_LOG_PATH = (
    RUN_DIR
    / f"outer_fold_{OUTER_FOLD}_run.log"
)


# ============================================================
# LOGGER
# ============================================================

class TeeLogger:

    def __init__(self, path: Path):
        self.file = path.open(
            "a",
            encoding="utf-8"
        )

    def print(self, *args):
        message = " ".join(
            str(x)
            for x in args
        )

        print(message)

        self.file.write(
            message + "\n"
        )

        self.file.flush()
        os.fsync(
            self.file.fileno()
        )

    def close(self):
        self.file.flush()
        os.fsync(
            self.file.fileno()
        )
        self.file.close()


logger = TeeLogger(
    RUN_LOG_PATH
)


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(
                chunk
            )

    return h.hexdigest()


def sha256_text(value: str) -> str:

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def append_jsonl(
    path: Path,
    record: dict
) -> None:

    with path.open(
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            )
            + "\n"
        )

        f.flush()
        os.fsync(
            f.fileno()
        )


def parse_context(
    value,
    query_id: str
) -> list[str]:

    if isinstance(
        value,
        list
    ):
        context = value

    elif isinstance(
        value,
        str
    ):

        try:

            context = json.loads(
                value
            )

        except json.JSONDecodeError as exc:

            raise RuntimeError(
                f"Invalid context JSON for "
                f"{query_id}: {exc}"
            ) from exc

    else:

        raise RuntimeError(
            f"Unsupported context_json type "
            f"for {query_id}: "
            f"{type(value).__name__}"
        )


    if (
        not isinstance(
            context,
            list
        )
        or not context
    ):

        raise RuntimeError(
            f"Context must be a non-empty "
            f"list for {query_id}"
        )


    texts = []

    for index, entry in enumerate(
        context
    ):

        if (
            not isinstance(
                entry,
                dict
            )
            or set(entry.keys())
            != {"text"}
        ):

            raise RuntimeError(
                f"Unexpected context schema "
                f"for {query_id}, "
                f"entry {index}"
            )


        text = entry["text"]

        if (
            not isinstance(
                text,
                str
            )
            or not text.strip()
        ):

            raise RuntimeError(
                f"Invalid context text "
                f"for {query_id}, "
                f"entry {index}"
            )

        texts.append(
            text
        )

    return texts


def load_completed_keys(
    path: Path
) -> set:

    completed = set()

    if not path.exists():
        return completed


    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1
        ):

            if not line.strip():
                continue

            try:

                record = json.loads(
                    line
                )

            except json.JSONDecodeError as exc:

                raise RuntimeError(
                    f"Existing Fold {OUTER_FOLD} "
                    f"JSONL has invalid JSON at "
                    f"line {line_number}: {exc}"
                ) from exc


            if (
                record.get(
                    "record_type"
                )
                != "baseline_judgment"
            ):
                continue


            if (
                record.get(
                    "status"
                )
                != "success"
            ):
                continue


            required = [
                "judge_id",
                "language",
                "query_id",
                "sentence_id",
                "outer_fold",
            ]

            missing = [
                field
                for field in required
                if field not in record
            ]

            if missing:

                raise RuntimeError(
                    f"Completed record at line "
                    f"{line_number} is missing "
                    f"{missing}"
                )


            key = (
                str(
                    record["judge_id"]
                ),

                str(
                    record["language"]
                )
                .strip()
                .upper(),

                str(
                    record["query_id"]
                ),

                int(
                    record["sentence_id"]
                ),

                int(
                    record["outer_fold"]
                ),
            )

            completed.add(
                key
            )

    return completed


# ============================================================
# LOAD LOCKED PROMPT
# ============================================================

if not CANONICAL_PATH.exists():
    logger.close()
    raise FileNotFoundError(
        CANONICAL_PATH
    )

if not ASSIGNMENTS_PATH.exists():
    logger.close()
    raise FileNotFoundError(
        ASSIGNMENTS_PATH
    )

if not PROMPT_DIR.exists():
    logger.close()
    raise FileNotFoundError(
        PROMPT_DIR
    )


if str(PROMPT_DIR) not in sys.path:

    sys.path.insert(
        0,
        str(PROMPT_DIR)
    )


from baseline_judge import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    RESPONSE_SCHEMA,
    FactualityJudgment,
    format_user_input,
)


# ============================================================
# HEADER
# ============================================================

logger.print(
    "=" * 70
)

logger.print(
    "QWEN3-8B OFFICIAL BASELINE"
)

logger.print(
    f"OUTER FOLD {OUTER_FOLD}"
)

logger.print(
    "=" * 70
)

logger.print(
    "Prompt version:",
    PROMPT_VERSION
)

logger.print(
    "Judge:",
    JUDGE_ID
)

logger.print(
    "Model:",
    MODEL
)

logger.print(
    "Seed:",
    SEED
)

logger.print(
    "Temperature:",
    TEMPERATURE
)

logger.print(
    "Think:",
    THINK
)


# ============================================================
# 1. FROZEN HASH CHECK
# ============================================================

logger.print("")

logger.print(
    "Checking frozen input hashes..."
)

canonical_hash = sha256_file(
    CANONICAL_PATH
)

assignments_hash = sha256_file(
    ASSIGNMENTS_PATH
)

logger.print(
    "Canonical SHA-256   :",
    canonical_hash
)

logger.print(
    "Assignments SHA-256 :",
    assignments_hash
)

if (
    canonical_hash
    != EXPECTED_CANONICAL_SHA256
):

    logger.close()

    raise RuntimeError(
        "Canonical dataset SHA-256 mismatch."
    )


if (
    assignments_hash
    != EXPECTED_ASSIGNMENTS_SHA256
):

    logger.close()

    raise RuntimeError(
        "Assignments SHA-256 mismatch."
    )


logger.print(
    "Frozen input hashes: PASS"
)


# ============================================================
# 2. OLLAMA VERSION
# ============================================================

try:

    with urllib.request.urlopen(
        f"{OLLAMA_HOST}/api/version",
        timeout=5
    ) as response:

        ollama_version = json.loads(
            response
            .read()
            .decode("utf-8")
        )

except Exception as exc:

    logger.close()

    raise RuntimeError(
        f"Could not contact Ollama: {exc}"
    ) from exc


logger.print(
    "Ollama API version:",
    ollama_version
)

actual_ollama_version = str(
    ollama_version.get(
        "version",
        ""
    )
)

if (
    actual_ollama_version
    != EXPECTED_OLLAMA_VERSION
):

    logger.close()

    raise RuntimeError(
        "Ollama version mismatch. "
        f"Expected {EXPECTED_OLLAMA_VERSION}, "
        f"got {actual_ollama_version}"
    )


# ============================================================
# 3. MODEL ID
# ============================================================

model_list = subprocess.run(
    [
        "ollama",
        "list"
    ],
    capture_output=True,
    text=True,
    check=False
)

if model_list.returncode != 0:

    logger.close()

    raise RuntimeError(
        "ollama list failed:\n"
        + model_list.stderr
    )


model_id = None

for line in (
    model_list.stdout
    .splitlines()
):

    line = line.strip()

    if (
        not line
        or line.startswith("NAME")
    ):
        continue

    parts = line.split()

    if (
        len(parts) >= 2
        and parts[0] == MODEL
    ):

        model_id = parts[1]
        break


if model_id is None:

    logger.close()

    raise RuntimeError(
        f"Could not locate {MODEL!r}."
    )


logger.print(
    "Qwen model ID:",
    model_id
)

if not (
    model_id == EXPECTED_MODEL_ID
    or model_id.startswith(
        EXPECTED_MODEL_ID
    )
):

    logger.close()

    raise RuntimeError(
        "Model ID mismatch. "
        f"Expected {EXPECTED_MODEL_ID}, "
        f"got {model_id}"
    )


logger.print(
    "Model identity: PASS"
)


# ============================================================
# 4. GPU INVENTORY
# ============================================================

logger.print("")

logger.print(
    "Checking NVIDIA GPU availability..."
)

gpu_inventory = subprocess.run(
    [
        "bash",
        "-lc",
        "nvidia-smi -L"
    ],
    capture_output=True,
    text=True,
    check=False
)

if gpu_inventory.returncode != 0:

    logger.close()

    raise RuntimeError(
        "nvidia-smi -L failed:\n"
        + gpu_inventory.stderr
    )


if "Tesla T4" not in (
    gpu_inventory.stdout
):

    logger.close()

    raise RuntimeError(
        "Tesla T4 was not detected.\n"
        + gpu_inventory.stdout
    )


logger.print(
    "NVIDIA GPU inventory: PASS"
)

logger.print(
    gpu_inventory.stdout.strip()
)


# ============================================================
# 5. GPU WARM-UP
#
# Important:
# `ollama ps` is allowed to be empty before loading.
# We warm the model first, then verify placement.
# ============================================================

ollama_ps_before = subprocess.run(
    [
        "ollama",
        "ps"
    ],
    capture_output=True,
    text=True,
    check=False
)

logger.print("")

logger.print(
    "Ollama process placement BEFORE warm-up:"
)

if (
    ollama_ps_before.stdout
    .strip()
):

    logger.print(
        ollama_ps_before.stdout.strip()
    )

else:

    logger.print(
        "(model currently not loaded)"
    )


logger.print("")

logger.print(
    "Warming Qwen model for GPU verification..."
)


warmup_payload = {
    "model": MODEL,

    "messages": [
        {
            "role": "user",
            "content": "Reply with exactly: READY",
        }
    ],

    "stream": False,

    "think": THINK,

    "options": {
        "temperature": TEMPERATURE,
        "seed": SEED,
    },
}


warmup_body = json.dumps(
    warmup_payload,
    ensure_ascii=False,
    separators=(",", ":")
).encode("utf-8")


warmup_request = (
    urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",

        data=warmup_body,

        headers={
            "Content-Type":
                "application/json"
        },

        method="POST"
    )
)


warmup_start = time.perf_counter()


try:

    with urllib.request.urlopen(
        warmup_request,
        timeout=TIMEOUT_SECONDS
    ) as response:

        warmup_raw = (
            response
            .read()
            .decode("utf-8")
        )

except Exception as exc:

    logger.close()

    raise RuntimeError(
        "Qwen warm-up failed: "
        f"{type(exc).__name__}: {exc}"
    ) from exc


warmup_latency = (
    time.perf_counter()
    - warmup_start
)


try:

    warmup_response = json.loads(
        warmup_raw
    )

except json.JSONDecodeError as exc:

    logger.close()

    raise RuntimeError(
        "Warm-up returned invalid JSON: "
        f"{exc}"
    ) from exc


warmup_message = (
    warmup_response.get(
        "message"
    )
)

if not isinstance(
    warmup_message,
    dict
):

    logger.close()

    raise RuntimeError(
        "Warm-up response has no message."
    )


warmup_content = (
    warmup_message.get(
        "content"
    )
)

if warmup_content != "READY":

    logger.close()

    raise RuntimeError(
        "Unexpected warm-up response: "
        f"{warmup_content!r}"
    )


logger.print(
    "Warm-up response: READY"
)

logger.print(
    f"Warm-up latency: "
    f"{warmup_latency:.3f}s"
)


# ============================================================
# 6. VERIFY GPU AFTER WARM-UP
# ============================================================

ollama_ps_after = subprocess.run(
    [
        "ollama",
        "ps"
    ],
    capture_output=True,
    text=True,
    check=False
)

logger.print("")

logger.print(
    "Ollama process placement AFTER warm-up:"
)

logger.print(
    ollama_ps_after.stdout.strip()
)


if MODEL not in (
    ollama_ps_after.stdout
):

    logger.close()

    raise RuntimeError(
        f"{MODEL} did not appear in "
        "`ollama ps` after warm-up."
    )


if "100% GPU" not in (
    ollama_ps_after.stdout
):

    logger.close()

    raise RuntimeError(
        "Qwen is not reported as 100% GPU "
        "after warm-up.\n\n"
        + ollama_ps_after.stdout
    )


logger.print(
    "GPU placement after warm-up: PASS"
)


# ============================================================
# 7. GPU STATUS SNAPSHOT
# ============================================================

gpu_status = subprocess.run(
    [
        "bash",
        "-lc",
        (
            "nvidia-smi "
            "--query-gpu=index,name,"
            "memory.used,memory.total,"
            "utilization.gpu "
            "--format=csv,noheader"
        )
    ],
    capture_output=True,
    text=True,
    check=False
)

if gpu_status.returncode != 0:

    logger.close()

    raise RuntimeError(
        "GPU status query failed:\n"
        + gpu_status.stderr
    )


logger.print("")

logger.print(
    "NVIDIA status after warm-up:"
)

logger.print(
    gpu_status.stdout.strip()
)


# ============================================================
# 8. LOAD ONLY NON-GOLD DATA
# ============================================================

DATA_COLUMNS = [
    "language",
    "query_id",
    "sentence_id",
    "query",
    "context_json",
    "sentence",
]

ASSIGNMENT_COLUMNS = [
    "language",
    "query_id",
    "query_key",
    "outer_fold",
]

logger.print("")

logger.print(
    "Loading canonical non-gold columns..."
)

df = pd.read_parquet(
    CANONICAL_PATH,
    columns=DATA_COLUMNS,
    engine="pyarrow"
)

assignments = pd.read_parquet(
    ASSIGNMENTS_PATH,
    columns=ASSIGNMENT_COLUMNS,
    engine="pyarrow"
)


# Explicit gold safety check.
GOLD_COLUMNS = {
    "gold_factuality",
    "gold_relevance",
    "gold_fine_grained_factuality",
    "gold_source",
    "raw_factuality_json",
    "raw_relevance_json",
    "raw_fine_grained_factuality_json",
}

gold_loaded = GOLD_COLUMNS.intersection(
    df.columns
)

if gold_loaded:

    logger.close()

    raise RuntimeError(
        "Gold-derived columns were loaded: "
        f"{sorted(gold_loaded)}"
    )


logger.print(
    "Canonical non-gold rows:",
    len(df)
)

logger.print(
    "Canonical columns loaded:",
    list(df.columns)
)

logger.print(
    "Gold-label columns loaded: NONE"
)


# ============================================================
# 9. NORMALIZE FOLD KEYS
# ============================================================

df["language"] = (
    df["language"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df["query_id"] = (
    df["query_id"]
    .astype(str)
)

assignments["language"] = (
    assignments["language"]
    .astype(str)
    .str.strip()
    .str.upper()
)

assignments["query_id"] = (
    assignments["query_id"]
    .astype(str)
)

assignments["query_key"] = (
    assignments["language"]
    + "::"
    + assignments["query_id"]
)

assignments["outer_fold"] = (
    assignments["outer_fold"]
    .astype(int)
)


if (
    assignments["query_key"]
    .duplicated()
    .any()
):

    logger.close()

    raise RuntimeError(
        "Duplicate query_key in frozen "
        "assignments."
    )


assignment_map = (
    assignments
    .set_index("query_key")
    ["outer_fold"]
    .to_dict()
)


df["query_key"] = (
    df["language"]
    + "::"
    + df["query_id"]
)

df["outer_fold"] = (
    df["query_key"]
    .map(
        assignment_map
    )
)


if (
    df["outer_fold"]
    .isna()
    .any()
):

    missing = (
        df.loc[
            df["outer_fold"].isna(),
            "query_key",
        ]
        .drop_duplicates()
        .tolist()
    )

    logger.close()

    raise RuntimeError(
        "Canonical queries missing "
        f"split assignments: {missing[:20]}"
    )


df["outer_fold"] = (
    df["outer_fold"]
    .astype(int)
)


# ============================================================
# 10. QUERY-LEVEL FOLD INTEGRITY
# ============================================================

query_fold_counts = (
    df.groupby(
        "query_key"
    )["outer_fold"]
    .nunique()
)

if (
    query_fold_counts != 1
).any():

    logger.close()

    raise RuntimeError(
        "At least one query appears "
        "in multiple outer folds."
    )


# ============================================================
# 11. SELECT FOLD 1
# ============================================================

selected = (
    df[
        df["outer_fold"]
        == OUTER_FOLD
    ]
    .sort_values(
        [
            "language",
            "query_id",
            "sentence_id",
        ],
        kind="mergesort"
    )
    .reset_index(
        drop=True
    )
)

observed_sentence_rows = (
    len(selected)
)

observed_query_rows = (
    selected[
        "query_key"
    ].nunique()
)

logger.print("")

logger.print(
    f"Frozen outer fold {OUTER_FOLD}: "
    f"{observed_sentence_rows} rows / "
    f"{observed_query_rows} queries"
)


if (
    observed_sentence_rows
    != EXPECTED_SENTENCE_ROWS
):

    logger.close()

    raise RuntimeError(
        f"Expected "
        f"{EXPECTED_SENTENCE_ROWS} "
        f"sentence rows but found "
        f"{observed_sentence_rows}."
    )


if (
    observed_query_rows
    != EXPECTED_QUERY_ROWS
):

    logger.close()

    raise RuntimeError(
        f"Expected "
        f"{EXPECTED_QUERY_ROWS} "
        f"queries but found "
        f"{observed_query_rows}."
    )


logger.print(
    "Outer-fold structure: PASS"
)


# ============================================================
# 12. CHECKPOINT VALIDATION
# ============================================================

completed = load_completed_keys(
    RUN_JSONL
)


expected_fold_keys = {
    (
        JUDGE_ID,

        str(row["language"])
        .strip()
        .upper(),

        str(row["query_id"]),

        int(row["sentence_id"]),

        OUTER_FOLD,
    )

    for row in selected.to_dict(
        orient="records"
    )
}


unexpected_completed = (
    completed
    - expected_fold_keys
)

if unexpected_completed:

    logger.close()

    raise RuntimeError(
        "Existing checkpoint contains "
        "successful records outside Fold "
        f"{OUTER_FOLD}: "
        f"{list(unexpected_completed)[:20]}"
    )


logger.print("")

logger.print(
    "Already-completed successful records:",
    len(completed)
)

logger.print(
    "Remaining records:",
    len(selected)
    - len(completed)
)


# ============================================================
# 13. ENVIRONMENT SNAPSHOT
# ============================================================

environment = {

    "timestamp_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "experiment":
        "EXP1_2_BASELINE_LIVE",

    "run_type":
        "official_baseline_outer_fold",

    "outer_fold":
        OUTER_FOLD,

    "judge_id":
        JUDGE_ID,

    "provider":
        "ollama",

    "model":
        MODEL,

    "model_id":
        model_id,

    "ollama_version":
        actual_ollama_version,

    "prompt_version":
        PROMPT_VERSION,

    "seed":
        SEED,

    "temperature":
        TEMPERATURE,

    "think":
        THINK,

    "request_body_sha256_spec":
        "sha256(UTF-8 bytes of json.dumps(payload, ensure_ascii=False, separators=(\",\", \":\")))",

    "cuda_visible_devices":
        os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ),

    "gpu_inventory":
        gpu_inventory.stdout.strip(),

    "gpu_status_after_warmup":
        gpu_status.stdout.strip(),

    "ollama_ps_before_warmup":
        ollama_ps_before.stdout.strip(),

    "ollama_ps_after_warmup":
        ollama_ps_after.stdout.strip(),

    "warmup_used":
        True,

    "warmup_response":
        warmup_content,

    "warmup_latency_seconds":
        warmup_latency,

    "canonical_sha256":
        canonical_hash,

    "assignments_sha256":
        assignments_hash,

    "sentence_rows":
        observed_sentence_rows,

    "query_rows":
        observed_query_rows,

    "gold_columns_loaded":
        False,

    "gold_labels_sent":
        False,

    "tools_enabled":
        False,

    "web_search_enabled":
        False,

    "external_retrieval_enabled":
        False,
}


ENVIRONMENT_PATH.write_text(
    json.dumps(
        environment,
        ensure_ascii=False,
        indent=2
    )
    + "\n",
    encoding="utf-8"
)


# ============================================================
# 14. OFFICIAL QWEN REQUEST
# ============================================================

def call_qwen(
    exact_request_text: str
):

    # IMPORTANT:
    # This request structure intentionally matches the
    # Fold 0 runner so the baseline condition stays identical.
    #
    # The system instruction is supplied as the system message,
    # while exact_request_text is the recorded combined text
    # used by the previous Fold 0 runner as the user message.

    payload = {

        "model":
            MODEL,

        "messages": [
            {
                "role":
                    "system",

                "content":
                    SYSTEM_INSTRUCTION,
            },

            {
                "role":
                    "user",

                "content":
                    exact_request_text,
            },
        ],

        "stream":
            False,

        "think":
            THINK,

        "format":
            RESPONSE_SCHEMA,

        "options": {
            "temperature":
                TEMPERATURE,

            "seed":
                SEED,
        },
    }


    request_body = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":")
    )

    request_bytes = (
        request_body
        .encode("utf-8")
    )


    request_body_sha256 = (
        hashlib.sha256(
            request_bytes
        ).hexdigest()
    )


    retry_errors = []


    for attempt in range(
        1,
        MAX_ATTEMPTS + 1
    ):

        request = (
            urllib.request.Request(
                f"{OLLAMA_HOST}/api/chat",

                data=request_bytes,

                headers={
                    "Content-Type":
                        "application/json"
                },

                method="POST"
            )
        )


        started = (
            time.perf_counter()
        )


        try:

            with urllib.request.urlopen(
                request,
                timeout=TIMEOUT_SECONDS
            ) as response:

                raw_bytes = (
                    response.read()
                )


            latency = (
                time.perf_counter()
                - started
            )


            raw_text = (
                raw_bytes
                .decode("utf-8")
            )


            response_json = json.loads(
                raw_text
            )


            message = (
                response_json.get(
                    "message"
                )
            )


            if not isinstance(
                message,
                dict
            ):

                raise RuntimeError(
                    "Ollama response missing "
                    "'message'."
                )


            content = (
                message.get(
                    "content"
                )
            )


            if (
                not isinstance(
                    content,
                    str
                )
                or not content.strip()
            ):

                raise RuntimeError(
                    "Ollama returned empty "
                    "message.content."
                )


            try:

                parsed = json.loads(
                    content
                )

            except json.JSONDecodeError as exc:

                raise RuntimeError(
                    "Qwen returned invalid "
                    f"JSON: {exc}"
                ) from exc


            judgment = (
                FactualityJudgment
                .model_validate(
                    parsed
                )
            )


            decision = (
                judgment.model_dump()
            )


            if decision[
                "verdict"
            ] not in {
                "Supported",
                "Not Supported"
            }:

                raise RuntimeError(
                    "Invalid verdict."
                )


            if (
                not isinstance(
                    decision[
                        "rationale"
                    ],
                    str
                )
                or not decision[
                    "rationale"
                ].strip()
            ):

                raise RuntimeError(
                    "Empty rationale."
                )


            usage = {

                "prompt_eval_count":
                    response_json.get(
                        "prompt_eval_count"
                    ),

                "prompt_eval_cached_count":
                    response_json.get(
                        "prompt_eval_cached_count"
                    ),

                "eval_count":
                    response_json.get(
                        "eval_count"
                    ),

                "total_duration_ns":
                    response_json.get(
                        "total_duration"
                    ),

                "load_duration_ns":
                    response_json.get(
                        "load_duration"
                    ),

                "prompt_eval_duration_ns":
                    response_json.get(
                        "prompt_eval_duration"
                    ),

                "eval_duration_ns":
                    response_json.get(
                        "eval_duration"
                    ),
            }


            return {

                "decision":
                    decision,

                "latency_seconds":
                    latency,

                "attempt":
                    attempt,

                "retry_errors":
                    retry_errors,

                "raw_response":
                    response_json,

                "request_body_sha256":
                    request_body_sha256,

                "request_body_sha256_spec":
                    "sha256(UTF-8 bytes of json.dumps(payload, ensure_ascii=False, separators=(\",\", \":\")))",

                "usage":
                    usage,
            }


        except Exception as exc:

            retry_errors.append(
                {
                    "attempt":
                        attempt,

                    "error_type":
                        type(exc).__name__,

                    "error":
                        str(exc),
                }
            )


            if (
                attempt
                == MAX_ATTEMPTS
            ):
                break


            time.sleep(
                BACKOFF_SECONDS
                * (
                    2 ** (
                        attempt - 1
                    )
                )
            )


    raise RuntimeError(
        "Qwen request failed after "
        f"{MAX_ATTEMPTS} attempts. "
        f"Last error: "
        f"{retry_errors[-1]['error']}"
    )


# ============================================================
# 15. START OFFICIAL COLLECTION
# ============================================================

logger.print("")

logger.print(
    "=" * 70
)

logger.print(
    f"STARTING OFFICIAL QWEN "
    f"BASELINE — OUTER FOLD {OUTER_FOLD}"
)

logger.print(
    "=" * 70
)

logger.print(
    "Gold labels loaded: NO"
)

logger.print(
    "Gold labels sent: NO"
)

logger.print(
    "Tools/web/retrieval: DISABLED"
)

logger.print(
    "Request execution: SEQUENTIAL"
)

logger.print(
    "Checkpointing: FLUSH + FSYNC"
)

logger.print(
    "=" * 70
)


run_started = (
    datetime.now(
        timezone.utc
    ).isoformat()
)

successful_added = 0
failure_added = 0
skipped_existing = 0

last_request_start = None


# ============================================================
# 16. LOOP OVER FROZEN FOLD
# ============================================================

for position, row in enumerate(
    selected.to_dict(
        orient="records"
    ),
    start=1
):

    language = (
        str(row["language"])
        .strip()
        .upper()
    )

    query_id = str(
        row["query_id"]
    )

    sentence_id = int(
        row["sentence_id"]
    )


    key = (
        JUDGE_ID,
        language,
        query_id,
        sentence_id,
        OUTER_FOLD,
    )


    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    if key in completed:

        skipped_existing += 1

        continue


    # --------------------------------------------------------
    # Prepare exact prompt inputs
    # --------------------------------------------------------

    question = str(
        row["query"]
    ).strip()

    candidate_sentence = str(
        row["sentence"]
    ).strip()

    context_texts = parse_context(
        row["context_json"],
        query_id
    )


    # Locked prompt constructor.
    user_input = format_user_input(
        question=question,
        context_texts=context_texts,
        candidate_sentence=candidate_sentence
    )


    # Preserve the exact prompt text used by the
    # existing Fold 0 runner.
    exact_prompt = (
        SYSTEM_INSTRUCTION
        + "\n\n"
        + user_input
    )


    prompt_hash = sha256_text(
        exact_prompt
    )


    context_hashes = [
        sha256_text(text)
        for text in context_texts
    ]


    # --------------------------------------------------------
    # Sequential pacing
    # --------------------------------------------------------

    if (
        last_request_start
        is not None
    ):

        elapsed_since_start = (
            time.perf_counter()
            - last_request_start
        )

        wait_time = (
            MIN_REQUEST_INTERVAL_SECONDS
            - elapsed_since_start
        )

        if wait_time > 0:

            time.sleep(
                wait_time
            )


    last_request_start = (
        time.perf_counter()
    )


    # --------------------------------------------------------
    # Qwen request
    # --------------------------------------------------------

    try:

        result = call_qwen(
            exact_prompt
        )


        decision = result[
            "decision"
        ]

        raw_response = result[
            "raw_response"
        ]


        # ----------------------------------------------------
        # SUCCESS RECORD
        # ----------------------------------------------------

        record = {

            "record_type":
                "baseline_judgment",

            "status":
                "success",

            "timestamp_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "run_started_utc":
                run_started,

            "judge_id":
                JUDGE_ID,

            "provider":
                "ollama",

            "model":
                MODEL,

            "model_id":
                model_id,

            "ollama_version":
                actual_ollama_version,

            "prompt_version":
                PROMPT_VERSION,

            "seed":
                SEED,

            "temperature":
                TEMPERATURE,

            "think":
                THINK,

            "language":
                language,

            "query_id":
                query_id,

            "sentence_id":
                sentence_id,

            "outer_fold":
                OUTER_FOLD,

            "verdict":
                decision[
                    "verdict"
                ],

            "rationale":
                decision[
                    "rationale"
                ].strip(),

            "attempts_used":
                result[
                    "attempt"
                ],

            "retry_errors":
                result[
                    "retry_errors"
                ],

            "request_latency_seconds":
                result[
                    "latency_seconds"
                ],

            "usage":
                result[
                    "usage"
                ],

            "expected_api_cost_usd":
                0.0,

            "tools_enabled":
                False,

            "web_search_enabled":
                False,

            "external_retrieval_enabled":
                False,

            "input": {

                "question":
                    question,

                "context_texts":
                    context_texts,

                "candidate_sentence":
                    candidate_sentence,

                "exact_prompt":
                    exact_prompt,

                "full_request_text_sha256":
                    prompt_hash,

                "request_body_sha256":
                    result[
                        "request_body_sha256"
                    ],

                "request_body_sha256_spec":
                    result[
                        "request_body_sha256_spec"
                    ],

                "context_text_sha256":
                    context_hashes,
            },

            "raw_response":
                raw_response,
        }


        append_jsonl(
            RUN_JSONL,
            record
        )


        completed.add(
            key
        )


        successful_added += 1


        logger.print(
            f"[{position}/{len(selected)}] "
            f"{language} "
            f"q={query_id} "
            f"s={sentence_id} "
            f"-> {decision['verdict']} "
            f"({result['latency_seconds']:.2f}s)"
        )


    # --------------------------------------------------------
    # FAILURE RECORD
    # --------------------------------------------------------

    except Exception as exc:

        failure_record = {

            "record_type":
                "baseline_failure",

            "status":
                "failure",

            "timestamp_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "run_started_utc":
                run_started,

            "judge_id":
                JUDGE_ID,

            "provider":
                "ollama",

            "model":
                MODEL,

            "model_id":
                model_id,

            "ollama_version":
                actual_ollama_version,

            "prompt_version":
                PROMPT_VERSION,

            "seed":
                SEED,

            "temperature":
                TEMPERATURE,

            "think":
                THINK,

            "language":
                language,

            "query_id":
                query_id,

            "sentence_id":
                sentence_id,

            "outer_fold":
                OUTER_FOLD,

            "request_error_type":
                type(exc).__name__,

            "request_error":
                str(exc),

            "expected_api_cost_usd":
                0.0,

            "tools_enabled":
                False,

            "web_search_enabled":
                False,

            "external_retrieval_enabled":
                False,

            "input": {

                "question":
                    question,

                "context_texts":
                    context_texts,

                "candidate_sentence":
                    candidate_sentence,

                "exact_prompt":
                    exact_prompt,

                "full_request_text_sha256":
                    prompt_hash,

                "context_text_sha256":
                    context_hashes,
            },
        }


        append_jsonl(
            RUN_JSONL,
            failure_record
        )


        failure_added += 1


        logger.print(
            f"[FAIL {position}/{len(selected)}] "
            f"{language} "
            f"q={query_id} "
            f"s={sentence_id}: "
            f"{type(exc).__name__}: "
            f"{exc}"
        )


# ============================================================
# 17. FINAL CHECKPOINT
# ============================================================

final_completed = (
    load_completed_keys(
        RUN_JSONL
    )
)

final_unique_successes = (
    len(final_completed)
)

remaining = (
    observed_sentence_rows
    - final_unique_successes
)


if remaining == 0:

    status = "PASS"

elif successful_added == 0:

    status = "FAIL"

else:

    status = "PARTIAL_FAILURE"


# ============================================================
# 18. SAVE MANIFEST
# ============================================================

manifest = {

    "experiment_id":
        "EXP1_2_BASELINE_LIVE",

    "status":
        status,

    "judge_id":
        JUDGE_ID,

    "provider":
        "ollama",

    "model":
        MODEL,

    "model_id":
        model_id,

    "ollama_version":
        actual_ollama_version,

    "prompt_version":
        PROMPT_VERSION,

    "seed":
        SEED,

    "temperature":
        TEMPERATURE,

    "think":
        THINK,

    "request_body_sha256_spec":
        "sha256(UTF-8 bytes of json.dumps(payload, ensure_ascii=False, separators=(\",\", \":\")))",

    "outer_fold":
        OUTER_FOLD,

    "sentence_rows_in_fold":
        observed_sentence_rows,

    "unique_queries_in_fold":
        observed_query_rows,

    "successful_records_added":
        successful_added,

    "failure_records_added":
        failure_added,

    "skipped_existing_successes":
        skipped_existing,

    "unique_successful_records_total":
        final_unique_successes,

    "remaining_incomplete_records":
        remaining,

    "expected_api_cost_usd":
        0.0,

    "gold_columns_loaded":
        False,

    "gold_labels_sent_to_provider":
        False,

    "tools_enabled":
        False,

    "web_search_enabled":
        False,

    "external_retrieval_enabled":
        False,

    "canonical_sha256":
        canonical_hash,

    "assignments_sha256":
        assignments_hash,

    "output_jsonl":
        str(RUN_JSONL),

    "environment_json":
        str(ENVIRONMENT_PATH),

    "run_log":
        str(RUN_LOG_PATH),

    "note":
        (
            "Execution checkpoint only. "
            "No scientific metrics were calculated."
        ),
}


MANIFEST_PATH.write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2
    )
    + "\n",
    encoding="utf-8"
)


# ============================================================
# 19. FINAL REPORT
# ============================================================

logger.print("")

logger.print(
    "=" * 70
)

logger.print(
    f"QWEN3-8B BASELINE CHECKPOINT — "
    f"OUTER FOLD {OUTER_FOLD}"
)

logger.print(
    "=" * 70
)

logger.print(
    "Successful records added:",
    successful_added
)

logger.print(
    "Failure records added:",
    failure_added
)

logger.print(
    "Previously successful skipped:",
    skipped_existing
)

logger.print(
    "Unique successful total:",
    final_unique_successes
)

logger.print(
    "Remaining incomplete:",
    remaining
)

logger.print(
    "JSONL:",
    RUN_JSONL
)

logger.print(
    "Manifest:",
    MANIFEST_PATH
)

logger.print(
    "Environment:",
    ENVIRONMENT_PATH
)

logger.print(
    "Run log:",
    RUN_LOG_PATH
)

logger.print(
    "Status:",
    status
)

logger.print(
    "=" * 70
)

logger.close()
