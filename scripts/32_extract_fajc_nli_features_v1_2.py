#!/usr/bin/env python
"""FAJC Router v1.2: extract frozen multilingual NLI features.

Modes are explicit and mutually exclusive:
  --preflight-only : validate source/schema/cache without model download or writes
  --smoke-test     : load the pinned model and extract a few records into a separate dir
  --run-full       : extract features for all unique records in the DEV/CAL source artifact

No gold labels are included in the feature artifact or used by the extractor.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd()
INPUT_ARTIFACT = Path(
    "experiments/runs/fajc_rag/development/fajc_development_calibration.parquet"
)
EXPECTED_INPUT_SHA256 = "a9269f7d7071dd3ee3b3d7e919d29d7ff8df6e18f8db435629ce8c64f9714511"
MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODEL_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
FULL_OUTPUT = Path("experiments/runs/fajc_rag/router_v1_2_nli")
SMOKE_OUTPUT = Path("experiments/runs/fajc_rag/router_v1_2_nli_smoke")
KEY_COLS = ["language", "query_id", "sentence_id"]
TEXT_CONSISTENCY_COLS = [
    "language", "query_key", "context_group_id", "query", "sentence", "context_json"
]
FEATURE_CLASSES = ["entailment", "neutral", "contradiction"]
PASSAGE_WINDOW_TOKENS = 320
PASSAGE_WINDOW_OVERLAP_TOKENS = 64
REQUESTED_MAX_SEQUENCE_LENGTH = 512
DEFAULT_BATCH_SIZE = 4
DEFAULT_SMOKE_RECORDS = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_context(value: Any, record_label: str) -> list[str]:
    try:
        obj = json.loads(value) if isinstance(value, str) else value
    except Exception as exc:
        raise ValueError(f"{record_label}: context_json is invalid JSON: {exc}") from exc
    if not isinstance(obj, list) or len(obj) != 5:
        raise ValueError(
            f"{record_label}: expected exactly 5 context passages; got "
            f"{type(obj).__name__} with length {len(obj) if isinstance(obj, list) else 'N/A'}."
        )
    passages: list[str] = []
    for index, item in enumerate(obj):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ValueError(f"{record_label}: passage {index} is not a dict with string 'text'.")
        text = item["text"].strip()
        if not text:
            raise ValueError(f"{record_label}: passage {index} is empty.")
        passages.append(text)
    return passages


def inspect_source(path: Path, verify_hash: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not path.exists():
        raise FileNotFoundError(f"Source artifact not found: {path.resolve()}")
    actual_hash = sha256_file(path)
    if verify_hash and actual_hash != EXPECTED_INPUT_SHA256:
        raise RuntimeError(
            "Source artifact SHA-256 mismatch. Expected the frozen v1.1 development/calibration "
            f"artifact {EXPECTED_INPUT_SHA256}, observed {actual_hash}."
        )
    frame = pd.read_parquet(path)
    required = set(KEY_COLS + TEXT_CONSISTENCY_COLS + ["outer_evaluation_fold", "fajc_partition"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Source artifact lacks columns: {sorted(missing)}")
    if not set(frame["fajc_partition"].astype(str).unique()).issubset({"development", "calibration"}):
        raise ValueError("Input artifact contains an unexpected partition; refusing to process it.")
    if frame[KEY_COLS].isna().any().any():
        raise ValueError("Null values found in sentence identity keys.")

    # Each identity is represented in multiple eligible outer-fold DEV/CAL partitions.
    # Input text must be identical for all copies; labels are deliberately not inspected here.
    for col in TEXT_CONSISTENCY_COLS:
        cardinality = frame.groupby(KEY_COLS, dropna=False)[col].nunique(dropna=False)
        bad = cardinality[cardinality > 1]
        if not bad.empty:
            raise ValueError(
                f"Duplicate identity has inconsistent {col}; example key={bad.index[0]!r}."
            )

    unique = frame.drop_duplicates(subset=KEY_COLS, keep="first").reset_index(drop=True)
    expected_unique = 1352
    if len(unique) != expected_unique:
        raise ValueError(f"Expected {expected_unique} unique sentence identities, found {len(unique)}.")
    if unique.duplicated(subset=KEY_COLS).any():
        raise ValueError("Unique source table still has duplicate identities.")
    return frame, unique, actual_hash


def check_local_model_cache(model_id: str, revision: str) -> tuple[bool, str | None]:
    try:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_files_only=True,
        )
        return True, str(snapshot)
    except Exception:
        return False, None


def preflight(input_path: Path = INPUT_ARTIFACT) -> int:
    print("=" * 94)
    print("FAJC ROUTER V1.2 — NLI EXTRACTOR PREFLIGHT")
    print("No model download, inference, training, or output files.")
    print("=" * 94)
    print(f"Working directory: {Path.cwd()}")
    print(f"Source: {input_path.resolve()}")
    print(f"Pinned model: {MODEL_ID}@{MODEL_REVISION}")
    print(f"Requested max sequence length: {REQUESTED_MAX_SEQUENCE_LENGTH}")
    print(f"Passage window / overlap: {PASSAGE_WINDOW_TOKENS} / {PASSAGE_WINDOW_OVERLAP_TOKENS} tokens")

    module_status = {}
    for module in ["torch", "transformers", "huggingface_hub", "safetensors", "pyarrow"]:
        module_status[module] = importlib.util.find_spec(module) is not None
        print(f"{module}: {'available' if module_status[module] else 'NOT INSTALLED'}")
    missing_core = [m for m in ["pyarrow", "torch", "transformers", "huggingface_hub", "safetensors"] if not module_status[m]]
    if missing_core:
        print("PREFLIGHT BLOCKED: install missing dependencies in the project .venv: " + ", ".join(missing_core))
        return 2
    if not input_path.exists():
        print("SOURCE STATUS: MISSING")
        return 2
    frame, unique, source_hash = inspect_source(input_path)
    print(f"Source rows: {len(frame)}; unique sentence identities: {len(unique)}")
    print(f"Source SHA-256 matches locked artifact: {source_hash == EXPECTED_INPUT_SHA256}")
    print(f"Languages: {sorted(frame['language'].astype(str).unique().tolist())}")
    print(f"Partitions present: {sorted(frame['fajc_partition'].astype(str).unique().tolist())}")
    cached, snapshot = check_local_model_cache(MODEL_ID, MODEL_REVISION)
    print(f"Exact model revision cached locally: {cached}")
    if cached:
        print(f"Cached snapshot: {snapshot}")
    else:
        print("The smoke/full modes will require network access and download the pinned model files.")
        print("The Hugging Face repository contains duplicate model formats; this script requests safetensors.")
    print("CUDA availability:")
    try:
        import torch
        print(f"  torch={torch.__version__}; cuda={torch.cuda.is_available()}")
    except Exception as exc:
        print(f"  unable to inspect torch: {exc}")
    print("Preflight complete. No files were written.")
    return 0


def normalize_label(label: Any) -> str:
    value = str(label).strip().lower().replace("_", " ").replace("-", " ")
    value = " ".join(value.split())
    if "entailment" in value:
        return "entailment"
    if "contradiction" in value:
        return "contradiction"
    if "neutral" in value:
        return "neutral"
    return ""


def load_nli_model(batch_size: int, cpu_threads: int) -> tuple[Any, Any, dict[str, int], int, Any]:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(
            "Unable to import torch/transformers. Check the active .venv and installed packages."
        ) from exc

    torch.set_num_threads(max(1, int(cpu_threads)))
    print(f"Loading tokenizer {MODEL_ID}@{MODEL_REVISION} (network needed if uncached)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_fast=True,
        trust_remote_code=False,
        local_files_only=False,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("A fast tokenizer is required for auditable character offsets.")

    print("Loading pinned sequence-classification weights (safetensors; CPU)...", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=False,
    )
    model.to(torch.device("cpu"))
    model.float()  # mDeBERTa-v3 models are safer to execute in fp32 on CPU.
    model.eval()

    id2label_raw = getattr(model.config, "id2label", {}) or {}
    id2label = {int(k): str(v) for k, v in id2label_raw.items()}
    label_to_index: dict[str, int] = {}
    for idx, label in id2label.items():
        normalized = normalize_label(label)
        if normalized:
            if normalized in label_to_index:
                raise RuntimeError(f"Ambiguous duplicate NLI label mapping: {id2label}")
            label_to_index[normalized] = idx
    if set(label_to_index) != set(FEATURE_CLASSES):
        raise RuntimeError(
            "The loaded checkpoint does not expose an unambiguous three-way "
            f"entailment/neutral/contradiction mapping. id2label={id2label}."
        )
    if int(getattr(model.config, "num_labels", 0)) != 3:
        raise RuntimeError(f"Expected 3 model labels, found num_labels={model.config.num_labels}.")

    model_limit = int(getattr(model.config, "max_position_embeddings", REQUESTED_MAX_SEQUENCE_LENGTH))
    if model_limit < 64:
        raise RuntimeError(f"Implausible model max_position_embeddings={model_limit}.")
    max_seq_length = min(REQUESTED_MAX_SEQUENCE_LENGTH, model_limit)
    print(f"Model loaded: max_seq_length={max_seq_length}, label map={id2label}", flush=True)
    print(f"Inference: CPU, batch_size={batch_size}, cpu_threads={cpu_threads}", flush=True)
    return tokenizer, model, label_to_index, max_seq_length, torch


def make_windows_for_record(
    *, row: Any, record_id: str, record_order: int, tokenizer: Any, max_seq_length: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    language = str(row.language).upper()
    query_id = str(row.query_id)
    sentence_id = int(row.sentence_id)
    candidate = str(row.sentence).strip()
    if not candidate:
        raise ValueError(f"Empty candidate sentence: {language}/{query_id}/{sentence_id}")
    passages = parse_context(row.context_json, f"{language}/{query_id}/{sentence_id}")

    hypothesis_encoding = tokenizer(
        candidate,
        add_special_tokens=False,
        truncation=False,
    )
    hypothesis_tokens = list(hypothesis_encoding["input_ids"])
    special_count = int(tokenizer.num_special_tokens_to_add(pair=True))
    max_premise_tokens = max_seq_length - len(hypothesis_tokens) - special_count
    if max_premise_tokens < 8:
        raise ValueError(
            f"Candidate leaves fewer than 8 premise tokens: {language}/{query_id}/{sentence_id}; "
            f"hypothesis_tokens={len(hypothesis_tokens)}, specials={special_count}, max={max_seq_length}."
        )
    planned_window_tokens = min(PASSAGE_WINDOW_TOKENS, max_premise_tokens)
    overlap = min(PASSAGE_WINDOW_OVERLAP_TOKENS, max(0, planned_window_tokens - 1))

    window_tasks: list[dict[str, Any]] = []
    row_passage_summaries: list[dict[str, Any]] = []
    for passage_index, passage_text in enumerate(passages):
        passage_encoding = tokenizer(
            passage_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = [
            (int(start), int(end))
            for start, end in passage_encoding["offset_mapping"]
            if int(end) > int(start)
        ]
        token_count = len(offsets)
        if token_count == 0:
            raise ValueError(
                f"Passage has no token offsets: {language}/{query_id}/{sentence_id}/p{passage_index}"
            )
        coverage = np.zeros(token_count, dtype=np.int32)
        passage_task_indices: list[int] = []
        start_token = 0
        window_index = 0
        while start_token < token_count:
            end_token = min(start_token + planned_window_tokens, token_count)
            accepted: tuple[str, int, int, int] | None = None
            while end_token > start_token:
                char_start = offsets[start_token][0]
                char_end = offsets[end_token - 1][1]
                premise_chunk = passage_text[char_start:char_end]
                if not premise_chunk:
                    end_token -= 1
                    continue
                encoded = tokenizer(
                    premise_chunk,
                    candidate,
                    add_special_tokens=True,
                    truncation=False,
                    padding=False,
                )
                pair_length = len(encoded["input_ids"])
                if pair_length <= max_seq_length:
                    accepted = (premise_chunk, char_start, char_end, pair_length)
                    break
                end_token -= max(1, min(pair_length - max_seq_length, end_token - start_token))
            if accepted is None:
                raise ValueError(
                    f"Unable to fit premise chunk with complete candidate: "
                    f"{language}/{query_id}/{sentence_id}/p{passage_index}/w{window_index}"
                )

            premise_chunk, char_start, char_end, pair_length = accepted
            coverage[start_token:end_token] += 1
            task_index = len(window_tasks)
            passage_task_indices.append(task_index)
            window_tasks.append({
                "nli_record_id": record_id,
                "nli_record_order": int(record_order),
                "language": language,
                "query_id": query_id,
                "sentence_id": sentence_id,
                "query_key": str(row.query_key),
                "context_group_id": int(row.context_group_id),
                "passage_index": int(passage_index),
                "window_index": int(window_index),
                "passage_token_count": int(token_count),
                "window_start_token": int(start_token),
                "window_end_token": int(end_token),
                "window_token_count": int(end_token - start_token),
                "context_char_start": int(char_start),
                "context_char_end": int(char_end),
                "nli_pair_tokens": int(pair_length),
                "max_seq_length": int(max_seq_length),
                "premise_text": premise_chunk,
                "hypothesis_text": candidate,
                "premise_sha256": sha256_text(premise_chunk),
                "hypothesis_sha256": sha256_text(candidate),
            })
            if end_token >= token_count:
                break
            next_start = end_token - overlap
            if next_start <= start_token:
                next_start = start_token + 1
            start_token = next_start
            window_index += 1

        if np.any(coverage <= 0):
            missing_tokens = np.flatnonzero(coverage <= 0)[:10].tolist()
            raise RuntimeError(
                f"Premise token coverage gap at {language}/{query_id}/{sentence_id}/p{passage_index}: "
                f"{missing_tokens}"
            )

        row_passage_summaries.append({
            "nli_record_id": record_id,
            "nli_record_order": int(record_order),
            "language": language,
            "query_id": query_id,
            "sentence_id": sentence_id,
            "query_key": str(row.query_key),
            "context_group_id": int(row.context_group_id),
            "passage_index": int(passage_index),
            "passage_token_count": int(token_count),
            "window_count": int(len(passage_task_indices)),
            "passage_char_count": int(len(passage_text)),
            "candidate_token_count": int(len(hypothesis_tokens)),
        })

    return window_tasks, row_passage_summaries


def run_extraction(args: argparse.Namespace) -> int:
    source_path = Path(args.input_artifact)
    source_frame, unique, source_hash = inspect_source(source_path)
    smoke = bool(args.smoke_test)
    if smoke:
        # Choose different queries where possible, keeping a tiny representative, reproducible sample.
        selected_indices: list[int] = []
        seen_queries: set[str] = set()
        for idx, row in unique.iterrows():
            query_key = str(row.query_key)
            if query_key in seen_queries:
                continue
            selected_indices.append(int(idx))
            seen_queries.add(query_key)
            if len(selected_indices) >= int(args.smoke_records):
                break
        if len(selected_indices) < int(args.smoke_records):
            for idx in range(len(unique)):
                if idx not in selected_indices:
                    selected_indices.append(idx)
                if len(selected_indices) >= int(args.smoke_records):
                    break
        selected = unique.iloc[selected_indices].reset_index(drop=True)
        output_dir = Path(args.output_dir) if args.output_dir else SMOKE_OUTPUT
        run_mode = "smoke"
    else:
        selected = unique
        output_dir = Path(args.output_dir) if args.output_dir else FULL_OUTPUT
        run_mode = "full"

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {output_dir.resolve()}. "
            "Preserve old artifacts; choose a new --output-dir rather than overwriting them."
        )

    tokenizer, model, label_to_index, max_seq_length, torch = load_nli_model(
        batch_size=args.batch_size,
        cpu_threads=args.cpu_threads,
    )

    started = time.time()
    task_rows: list[dict[str, Any]] = []
    passage_meta: list[dict[str, Any]] = []
    feature_meta: list[dict[str, Any]] = []
    premises: list[str] = []
    hypotheses: list[str] = []
    windows_per_record: dict[str, list[int]] = {}

    for record_order, row in selected.iterrows():
        identity = [str(row.language).upper(), str(row.query_id), int(row.sentence_id)]
        record_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
        tasks, passage_summaries = make_windows_for_record(
            row=row,
            record_id=record_id,
            record_order=int(record_order),
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
        )
        windows_per_record[record_id] = list(range(len(task_rows), len(task_rows) + len(tasks)))
        task_rows.extend(tasks)
        passage_meta.extend(passage_summaries)
        premises.extend(item["premise_text"] for item in tasks)
        hypotheses.extend(item["hypothesis_text"] for item in tasks)
        feature_meta.append({
            "nli_record_id": record_id,
            "language": str(row.language).upper(),
            "query_id": str(row.query_id),
            "sentence_id": int(row.sentence_id),
            "query_key": str(row.query_key),
            "context_group_id": int(row.context_group_id),
            "nli_hypothesis_sha256": sha256_text(str(row.sentence).strip()),
            "nli_sentence_token_count": int(len(tokenizer(str(row.sentence).strip(), add_special_tokens=False)["input_ids"])),
        })
        if (record_order + 1) % 50 == 0 or record_order + 1 == len(selected):
            print(
                f"Prepared NLI pairs for {record_order + 1}/{len(selected)} records "
                f"({len(task_rows)} windows)...",
                flush=True,
            )

    if not task_rows:
        raise RuntimeError("No NLI pairs were generated.")

    # Predict in batches. The model remains frozen and in eval mode.
    progress_every = max(args.batch_size * 25, args.batch_size)
    for start in range(0, len(task_rows), args.batch_size):
        end = min(start + args.batch_size, len(task_rows))
        batch = tokenizer(
            premises[start:end],
            hypotheses[start:end],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        if int(batch["input_ids"].shape[1]) > max_seq_length:
            raise RuntimeError(
                f"Batch padded width {batch['input_ids'].shape[1]} exceeds max sequence length {max_seq_length}."
            )
        batch = {key: value.to("cpu") for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits
            probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        semantic = np.column_stack([
            probabilities[:, label_to_index["entailment"]],
            probabilities[:, label_to_index["neutral"]],
            probabilities[:, label_to_index["contradiction"]],
        ])
        if not np.isfinite(semantic).all():
            raise RuntimeError("Non-finite NLI probabilities.")
        if not np.allclose(semantic.sum(axis=1), 1.0, atol=1e-5):
            raise RuntimeError("NLI probability rows do not sum to one.")
        for offset, vals in enumerate(semantic):
            task_rows[start + offset]["p_entailment"] = float(vals[0])
            task_rows[start + offset]["p_neutral"] = float(vals[1])
            task_rows[start + offset]["p_contradiction"] = float(vals[2])
        if end == len(task_rows) or end % progress_every == 0:
            print(f"NLI inference: {end}/{len(task_rows)} windows", flush=True)

    windows = pd.DataFrame(task_rows)
    windows = windows.drop(columns=["premise_text", "hypothesis_text"])
    passage_rows: list[dict[str, Any]] = []
    for meta in passage_meta:
        group = windows.loc[
            windows["nli_record_id"].eq(meta["nli_record_id"])
            & windows["passage_index"].eq(meta["passage_index"])
        ]
        if group.empty:
            raise RuntimeError("Missing window predictions for a passage.")
        passage_row = dict(meta)
        for cls in FEATURE_CLASSES:
            scores = group[f"p_{cls}"].to_numpy(dtype=float)
            passage_row[f"nli_passage_{cls}_max_window"] = float(scores.max())
            passage_row[f"nli_passage_{cls}_mean_window"] = float(scores.mean())
        passage_rows.append(passage_row)
    passage_scores = pd.DataFrame(passage_rows)

    feature_rows: list[dict[str, Any]] = []
    for meta in feature_meta:
        passage_group = passage_scores.loc[
            passage_scores["nli_record_id"].eq(meta["nli_record_id"])
        ].sort_values("passage_index")
        if len(passage_group) != 5 or passage_group["passage_index"].tolist() != list(range(5)):
            raise RuntimeError(f"Record {meta['nli_record_id']} does not have 5 passage summaries.")
        feature = {k: v for k, v in meta.items() if k != "nli_sentence_token_count" and k != "nli_hypothesis_sha256"}
        feature["nli_sentence_token_count"] = meta["nli_sentence_token_count"]
        feature["nli_total_windows"] = int(windows[windows["nli_record_id"].eq(meta["nli_record_id"])].shape[0])
        feature["nli_total_passage_tokens"] = int(passage_group["passage_token_count"].sum())
        for cls in FEATURE_CLASSES:
            values = passage_group[f"nli_passage_{cls}_max_window"].to_numpy(dtype=float)
            ordered = np.sort(values)[::-1]
            feature[f"nli_{cls}_max"] = float(ordered[0])
            feature[f"nli_{cls}_mean"] = float(values.mean())
            feature[f"nli_{cls}_top2_mean"] = float(ordered[:2].mean())
            feature[f"nli_{cls}_min"] = float(values.min())
            feature[f"nli_{cls}_std"] = float(values.std(ddof=0))
        feature_rows.append(feature)
    features = pd.DataFrame(feature_rows)

    feature_columns = [
        f"nli_{cls}_{stat}"
        for cls in FEATURE_CLASSES
        for stat in ["max", "mean", "top2_mean", "min", "std"]
    ]
    if features["nli_record_id"].duplicated().any():
        raise RuntimeError("Duplicate NLI record IDs in feature table.")
    if not np.isfinite(features[feature_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite aggregated features.")

    # Avoid accidentally creating a mixed/partial output directory on an inference failure.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        feature_path = temp_dir / "nli_features.parquet"
        passage_path = temp_dir / "nli_passage_scores.parquet"
        window_path = temp_dir / "nli_window_audit.parquet"
        features.to_parquet(feature_path, index=False, engine="pyarrow")
        passage_scores.to_parquet(passage_path, index=False, engine="pyarrow")
        windows.to_parquet(window_path, index=False, engine="pyarrow")
        manifest = {
            "experiment_id": "EXP3_FAJC_NLI_ROUTER_V1_2",
            "status": "SMOKE_ONLY_NOT_FOR_EVALUATION" if smoke else "FEATURES_EXTRACTED_PENDING_INDEPENDENT_AUDIT",
            "run_mode": run_mode,
            "input_artifact_path": str(source_path.resolve()),
            "input_artifact_sha256": source_hash,
            "input_source_rows": int(len(source_frame)),
            "input_unique_identities": int(len(unique)),
            "records_processed": int(len(features)),
            "nli_window_rows": int(len(windows)),
            "nli_passage_rows": int(len(passage_scores)),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_id2label": {str(k): v for k, v in model.config.id2label.items()},
            "semantic_label_to_model_index": label_to_index,
            "model_num_labels": int(model.config.num_labels),
            "torch_version": str(torch.__version__),
            "transformers_version": __import__("transformers").__version__,
            "device": "cpu",
            "cpu_threads": int(args.cpu_threads),
            "batch_size": int(args.batch_size),
            "max_sequence_length": int(max_seq_length),
            "passage_window_tokens": int(PASSAGE_WINDOW_TOKENS),
            "passage_window_overlap_tokens": int(PASSAGE_WINDOW_OVERLAP_TOKENS),
            "pair_direction": "premise=context passage window; hypothesis=candidate sentence",
            "passages_per_record": 5,
            "window_aggregation": "maximum of each NLI class probability across windows within a passage",
            "record_aggregation": "across the five passage maxima: max, mean, top-2 mean, min, population std for each NLI class",
            "feature_columns": feature_columns,
            "features_include_gold_labels": False,
            "frozen_nli_model_trained_or_finetuned": False,
            "gold_labels_used_for_feature_extraction": False,
            "calibration_used_for_feature_selection": False,
            "outer_test_artifact_loaded": False,
            "outer_test_labels_or_predictions_used": False,
            "source_identity_key": KEY_COLS,
            "feature_file": feature_path.name,
            "feature_file_sha256": sha256_file(feature_path),
            "passage_file": passage_path.name,
            "passage_file_sha256": sha256_file(passage_path),
            "window_file": window_path.name,
            "window_file_sha256": sha256_file(window_path),
            "elapsed_seconds": round(time.time() - started, 3),
            "host_platform": platform.platform(),
            "python_version": sys.version.split()[0],
        }
        json_dump(temp_dir / "nli_feature_manifest.json", manifest)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory became non-empty during run: {output_dir}")
        if output_dir.exists():
            output_dir.rmdir()
        temp_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print("\n" + "=" * 94)
    print(f"Extraction complete: {output_dir.resolve()}")
    print(f"Records processed: {len(features)}; NLI window rows: {len(windows)}")
    print(f"Manifest status: {manifest['status']}")
    if smoke:
        print("SMOKE ONLY: do not use this limited feature table for router evaluation.")
    else:
        print("Next step: run the independent v1.2 feature auditor before development CV.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight-only", action="store_true", help="Validate dependencies/source/cache without downloading or writing.")
    modes.add_argument("--smoke-test", action="store_true", help="Download/load the pinned model if needed and process a small sample into a separate smoke directory.")
    modes.add_argument("--run-full", action="store_true", help="Extract features for all unique records in the locked DEV/CAL source artifact.")
    parser.add_argument("--input-artifact", default=str(INPUT_ARTIFACT), help="Frozen development/calibration source parquet.")
    parser.add_argument("--output-dir", default=None, help="Optional new output directory; must not already contain files.")
    parser.add_argument("--smoke-records", type=int, default=DEFAULT_SMOKE_RECORDS, help="Unique query records used by --smoke-test (default: 4).")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="CPU inference batch size (default: 4; reduce to 1 or 2 if RAM is limited).")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1), help="Torch CPU threads (default: up to 4).")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise SystemExit("--batch-size and --cpu-threads must be positive integers.")
    if args.smoke_records < 1:
        raise SystemExit("--smoke-records must be positive.")
    if args.preflight_only:
        return preflight(Path(args.input_artifact))
    return run_extraction(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Any completed output artifacts, if present, must be inspected before retrying.")
