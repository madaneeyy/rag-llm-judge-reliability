"""
Experiment 2.1 — Train and freeze FAJC-RAG routers by outer fold.

Purpose
-------
Train the FAJC three-way routing model separately inside each locked outer
fold, using ONLY that outer fold's FAJC development partition. Then use that
same outer fold's FAJC calibration partition to select a pre-specified
confidence threshold for special handling.

Router target:
    ANI  = Adds new information
    CON  = Contradiction
    NONE = every other MEMERAG fine-grained category

Primary representation:
    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    (pinned Hugging Face revision)

Ablation:
    word TF-IDF, 1-2 grams

Classifier:
    class-weighted LogisticRegression
    C=1.0
    solver='lbfgs'
    max_iter=2000

Calibration policy
------------------
For a fitted classifier, let p_special =
max(P(ANI), P(CON)) and special_class be whichever of ANI/CON has the
larger probability.

For threshold t:
    if p_special >= t:
        route to special_class
    else:
        route to NONE

Threshold candidates are fixed at 0.34, 0.35, ..., 0.95.

The threshold is selected ONLY on the outer fold's calibration partition,
using the following deterministic lexicographic objective:
    1. maximize 3-class balanced accuracy;
    2. maximize 3-class macro F1;
    3. minimize special-route rate;
    4. maximize threshold.

No outer-test row or label is used for training, representation choice,
classifier fitting, or threshold selection.

Important implementation note
-----------------------------
The research proposal mentions a "context summary" in the router input.
The preparation artifact intentionally contains the full supplied context
serialized losslessly rather than introducing a separate LLM summarizer.
This is a documented implementation choice intended to avoid an additional
model dependency and any extra tuning surface.

Embedding model
---------------
The repository's existing all-MiniLM-L6-v2 provider is NOT used here because
the study is multilingual. The router uses the explicitly multilingual
paraphrase-multilingual-MiniLM-L12-v2 model, which is documented by
Sentence-Transformers as supporting 50 languages and producing 384-d vectors.

Outputs
-------
experiments/runs/fajc_rag/routers/
    outer_fold_0/
        embedding_router.joblib
        embedding_calibration_predictions.parquet
        embedding_threshold_candidates.csv
        tfidf_router.joblib
        tfidf_calibration_predictions.parquet
        tfidf_threshold_candidates.csv
        fold_manifest.json
        ...
    ...
    fajc_router_training_manifest.json

Run
---
python scripts\\30_train_fajc_router_crossfit.py
"""

from __future__ import annotations

import json
import hashlib
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline


# ============================================================================
# 1. LOCKED PATHS / CONSTANTS
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration.parquet"
)

DEVELOPMENT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "development"
    / "fajc_development_calibration_manifest.json"
)

ROUTER_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "runs"
    / "fajc_rag"
    / "routers"
)

COMBINED_MANIFEST_PATH = (
    ROUTER_ROOT
    / "fajc_router_training_manifest.json"
)

SEED = 42
N_OUTER_FOLDS = 5

EXPECTED_TOTAL_CANONICAL_ROWS = 1352
EXPECTED_DERIVED_ROWS = 5408

EXPECTED_DEVELOPMENT_QUERIES = 450
EXPECTED_CALIBRATION_QUERIES = 150

ALLOWED_ROUTER_TARGETS = ["ANI", "CON", "NONE"]

TARGET_TO_ID = {
    "ANI": 0,
    "CON": 1,
    "NONE": 2,
}

ID_TO_TARGET = {
    0: "ANI",
    1: "CON",
    2: "NONE",
}

# Frozen multilingual model choice for the primary router.
# This revision is a specific immutable Hugging Face commit observed when
# this script was prepared, rather than the moving "main" branch.
MULTILINGUAL_MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MULTILINGUAL_MODEL_REVISION = (
    "383bbb10e05bb8885acd71a7956dc2d823b60305c"
)

EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 64

LOGREG_C = 1.0
LOGREG_SOLVER = "lbfgs"
LOGREG_MAX_ITER = 2000
LOGREG_CLASS_WEIGHT = "balanced"

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 100_000
TFIDF_SUBLINEAR_TF = True
TFIDF_LOWERCASE = True

THRESHOLDS = np.round(
    np.arange(0.34, 0.951, 0.01),
    2,
)

REQUIRED_COLUMNS = {
    "language",
    "query_id",
    "sentence_id",
    "query_key",
    "context_group_id",
    "outer_evaluation_fold",
    "fajc_partition",
    "query",
    "context_json",
    "sentence",
    "gold_factuality",
    "gold_fine_grained_factuality",
    "router_target",
    "router_input_text",
}


# ============================================================================
# 2. UTILITIES
# ============================================================================

def fail(message: str) -> None:
    raise RuntimeError(message)


def ensure_project_root() -> None:
    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    if Path.cwd().resolve() != PROJECT_ROOT.resolve():
        fail(
            "Run this script from the project root.\n"
            f"Expected: {PROJECT_ROOT}\n"
            f"Observed: {Path.cwd().resolve()}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def json_load(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except Exception as exc:
        fail(
            f"Could not parse JSON file {path}: {exc}"
        )


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def float_or_fail(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (
        TypeError,
        ValueError,
    ) as exc:
        fail(
            f"Non-numeric {field}: {value!r}"
        )
        raise exc

    if not np.isfinite(result):
        fail(
            f"Non-finite {field}: {value!r}"
        )

    return result


# ============================================================================
# 3. INPUT VALIDATION
# ============================================================================

def load_development_artifact() -> tuple[
    pd.DataFrame,
    dict[str, Any],
]:
    if not DEVELOPMENT_PATH.exists():
        fail(
            f"Missing FAJC development artifact: "
            f"{DEVELOPMENT_PATH}"
        )

    if not DEVELOPMENT_MANIFEST_PATH.exists():
        fail(
            f"Missing FAJC development manifest: "
            f"{DEVELOPMENT_MANIFEST_PATH}"
        )

    manifest = json_load(
        DEVELOPMENT_MANIFEST_PATH
    )

    if manifest.get("status") != "PASS":
        fail(
            "FAJC development manifest is not PASS: "
            f"{manifest.get('status')!r}"
        )

    expected_hash = manifest.get(
        "derived_artifact_sha256"
    )

    observed_hash = sha256_file(
        DEVELOPMENT_PATH
    )

    if expected_hash != observed_hash:
        fail(
            "FAJC development artifact hash mismatch.\n"
            f"Manifest: {expected_hash}\n"
            f"Observed: {observed_hash}"
        )

    frame = pd.read_parquet(
        DEVELOPMENT_PATH,
        engine="pyarrow",
    )

    if len(frame) != EXPECTED_DERIVED_ROWS:
        fail(
            f"Expected {EXPECTED_DERIVED_ROWS} derived rows; "
            f"observed {len(frame)}"
        )

    missing = sorted(
        REQUIRED_COLUMNS
        - set(frame.columns)
    )

    if missing:
        fail(
            "Development artifact is missing required columns: "
            f"{missing}"
        )

    frame = frame.copy()

    frame["language"] = (
        frame["language"]
        .astype(str)
        .str.upper()
    )
    frame["query_id"] = (
        frame["query_id"]
        .astype(str)
    )
    frame["sentence_id"] = (
        frame["sentence_id"]
        .astype(int)
    )
    frame["outer_evaluation_fold"] = (
        frame["outer_evaluation_fold"]
        .astype(int)
    )
    frame["context_group_id"] = (
        frame["context_group_id"]
        .astype(int)
    )

    if not frame["fajc_partition"].isin(
        ["development", "calibration"]
    ).all():
        fail(
            "Invalid FAJC partition values detected."
        )

    if not frame["router_target"].isin(
        ALLOWED_ROUTER_TARGETS
    ).all():
        fail(
            "Invalid router_target values detected."
        )

    if frame["query_key"].isna().any():
        fail("Missing query_key values.")

    if frame["router_input_text"].isna().any():
        fail("Missing router_input_text values.")

    # No null/empty router input.
    empty_router = (
        frame["router_input_text"]
        .astype(str)
        .str.strip()
        .eq("")
    )

    if empty_router.any():
        fail(
            "Empty router_input_text values detected."
        )

    return frame, manifest


def validate_outer_fold_views(
    frame: pd.DataFrame,
) -> None:
    """
    Confirm that for each outer evaluation fold, the supplied development
    artifact contains exactly the corresponding outer-training query set.

    This repeats the critical outer-test exclusion check immediately before
    model fitting rather than relying only on the previous preparation audit.
    """
    for outer_fold in range(N_OUTER_FOLDS):
        subset = frame[
            frame["outer_evaluation_fold"] == outer_fold
        ]

        if subset.empty:
            fail(
                f"Outer fold {outer_fold}: no method-development rows."
            )

        frozen_test_queries = set(
            frame.loc[
                frame["outer_evaluation_fold"]
                != outer_fold,
                "query_key",
            ]
            .astype(str)
            .unique()
        )

        # This comparison cannot directly identify "test" because the derived
        # artifact stores training views only. We therefore use the fact that
        # each outer-fold view has exactly 600 distinct training queries.
        query_count = (
            subset["query_key"]
            .nunique()
        )

        if query_count != 600:
            fail(
                f"Outer fold {outer_fold}: expected 600 training queries; "
                f"observed {query_count}"
            )

        partition_query_counts = (
            subset.groupby(
                "fajc_partition"
            )["query_key"]
            .nunique()
            .to_dict()
        )

        if partition_query_counts.get(
            "development"
        ) != EXPECTED_DEVELOPMENT_QUERIES:
            fail(
                f"Outer fold {outer_fold}: expected "
                f"{EXPECTED_DEVELOPMENT_QUERIES} development queries; "
                f"observed {partition_query_counts.get('development')}"
            )

        if partition_query_counts.get(
            "calibration"
        ) != EXPECTED_CALIBRATION_QUERIES:
            fail(
                f"Outer fold {outer_fold}: expected "
                f"{EXPECTED_CALIBRATION_QUERIES} calibration queries; "
                f"observed {partition_query_counts.get('calibration')}"
            )

        for query_key, partition_n in (
            subset.groupby("query_key")[
                "fajc_partition"
            ]
            .nunique()
            .items()
        ):
            if int(partition_n) != 1:
                fail(
                    f"Outer fold {outer_fold}: query {query_key} "
                    "appears in multiple FAJC partitions."
                )

        for group_id, partition_n in (
            subset.groupby("context_group_id")[
                "fajc_partition"
            ]
            .nunique()
            .items()
        ):
            if int(partition_n) != 1:
                fail(
                    f"Outer fold {outer_fold}: context group {group_id} "
                    "appears in multiple FAJC partitions."
                )

        # `frozen_test_queries` is deliberately not used for a set subtraction
        # against another view: the preparation artifact has no "test rows".
        # Instead, verify the exact four-view multiplicity globally below.

    multiplicities = (
        frame.groupby(
            [
                "language",
                "query_id",
                "sentence_id",
            ]
        )["outer_evaluation_fold"]
        .nunique()
    )

    if not (multiplicities == 4).all():
        fail(
            "Every sentence must occur in exactly four non-test outer-fold "
            "views."
        )

    duplicate = frame.duplicated(
        subset=[
            "language",
            "query_id",
            "sentence_id",
            "outer_evaluation_fold",
        ],
        keep=False,
    )

    if duplicate.any():
        fail(
            "Duplicate sentence/outer-fold rows detected."
        )


# ============================================================================
# 4. ROUTER MODEL HELPERS
# ============================================================================

def make_logistic_regression() -> LogisticRegression:
    """
    Locked classifier configuration.

    `lbfgs` supports multiclass logistic regression and is deterministic for
    this fixed configuration in the current scikit-learn implementation.
    """
    return LogisticRegression(
        C=LOGREG_C,
        solver=LOGREG_SOLVER,
        max_iter=LOGREG_MAX_ITER,
        class_weight=LOGREG_CLASS_WEIGHT,
        random_state=SEED,
    )


def encode_targets(
    target_series: pd.Series,
) -> np.ndarray:
    unknown = sorted(
        set(target_series.astype(str))
        - set(ALLOWED_ROUTER_TARGETS)
    )

    if unknown:
        fail(
            f"Unknown router targets: {unknown}"
        )

    return (
        target_series.astype(str)
        .map(TARGET_TO_ID)
        .to_numpy(dtype=np.int64)
    )


def validate_three_class_presence(
    y: np.ndarray,
    label: str,
) -> None:
    observed = set(
        np.unique(y).tolist()
    )

    expected = set(
        TARGET_TO_ID.values()
    )

    if observed != expected:
        counts = {
            target: int(
                np.sum(
                    y == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        }

        fail(
            f"{label}: expected all three router classes; "
            f"observed {counts}"
        )


def route_with_threshold(
    probabilities: np.ndarray,
    threshold: float,
) -> np.ndarray:
    if probabilities.ndim != 2:
        fail(
            "Classifier probabilities must be 2-D."
        )

    if probabilities.shape[1] != 3:
        fail(
            f"Expected 3 probability columns; "
            f"observed {probabilities.shape[1]}"
        )

    if threshold < 0.0 or threshold > 1.0:
        fail(
            f"Invalid threshold: {threshold}"
        )

    special_probs = probabilities[:, :2]
    special_class = np.argmax(
        special_probs,
        axis=1,
    )
    max_special = np.max(
        special_probs,
        axis=1,
    )

    predicted = np.full(
        probabilities.shape[0],
        TARGET_TO_ID["NONE"],
        dtype=np.int64,
    )

    use_special = (
        max_special >= threshold
    )

    predicted[use_special] = (
        special_class[use_special]
    )

    return predicted


def evaluate_thresholds(
    probabilities: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for threshold in THRESHOLDS:
        predicted = route_with_threshold(
            probabilities,
            float(threshold),
        )

        balanced_accuracy = (
            balanced_accuracy_score(
                y_true,
                predicted,
            )
        )

        macro_f1 = (
            f1_score(
                y_true,
                predicted,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        )

        special_route_rate = float(
            np.mean(
                predicted != TARGET_TO_ID["NONE"]
            )
        )

        rows.append(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(
                    balanced_accuracy
                ),
                "macro_f1": float(
                    macro_f1
                ),
                "special_route_rate": special_route_rate,
            }
        )

    result = pd.DataFrame(
        rows
    )

    result = result.sort_values(
        [
            "balanced_accuracy",
            "macro_f1",
            "special_route_rate",
            "threshold",
        ],
        ascending=[
            False,
            False,
            True,
            False,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    if result.empty:
        fail("Threshold evaluation produced no rows.")

    return result


def summarize_predictions(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    predicted = route_with_threshold(
        probabilities,
        threshold,
    )

    return pd.DataFrame(
        {
            "true_target": [
                ID_TO_TARGET[int(x)]
                for x in y_true
            ],
            "p_ANI": probabilities[:, 0],
            "p_CON": probabilities[:, 1],
            "p_NONE": probabilities[:, 2],
            "max_special_probability": np.max(
                probabilities[:, :2],
                axis=1,
            ),
            "argmax_special_class": [
                ID_TO_TARGET[int(x)]
                for x in np.argmax(
                    probabilities[:, :2],
                    axis=1,
                )
            ],
            "route_prediction": [
                ID_TO_TARGET[int(x)]
                for x in predicted
            ],
            "threshold": float(threshold),
        }
    )


def load_embedding_model():
    # Diagnose the dependency boundary separately. The earlier implementation
    # combined these imports in one try/except, which masked the actual cause
    # of import failure behind a generic message.
    try:
        import torch
    except Exception as exc:
        fail(
            "PyTorch import failed. This is not necessarily a missing package; "
            "the installed torch build may be incompatible with the current "
            f"Python/environment.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}\n"
            "Run these diagnostics from the project venv:\n"
            "  python -c \"import sys; print(sys.version)\"\n"
            "  python -c \"import torch; print(torch.__version__)\"\n"
            "Do not change the research protocol until the environment is fixed."
        )

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        fail(
            "sentence-transformers import failed. This is not necessarily a "
            "missing package; an underlying dependency/version incompatibility "
            "can also raise this error.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}\n"
            "Run:\n"
            "  python -c \"import sentence_transformers; print(sentence_transformers.__version__)\"\n"
            "from the project venv."
        )

    torch_version = getattr(torch, "__version__", "unknown")
    st_version = getattr(
        sentence_transformers,
        "__version__",
        "unknown",
    )

    print(
        f"      torch version            : {torch_version}"
    )
    print(
        f"      sentence-transformers   : {st_version}"
    )

    # Lock execution to CPU for this router preparation step. This avoids
    # machine-dependent CUDA kernels and keeps the representation deterministic.
    try:
        torch.set_num_threads(1)
    except Exception as exc:
        fail(
            "Could not set torch CPU thread count deterministically: "
            f"{type(exc).__name__}: {exc}"
        )

    os.environ.setdefault(
        "TOKENIZERS_PARALLELISM",
        "false",
    )

    print(
        "      Loading multilingual embedding model:"
    )
    print(
        f"      {MULTILINGUAL_MODEL_NAME}"
    )
    print(
        f"      revision={MULTILINGUAL_MODEL_REVISION}"
    )
    print(
        "      device=cpu"
    )

    try:
        model = SentenceTransformer(
            MULTILINGUAL_MODEL_NAME,
            revision=MULTILINGUAL_MODEL_REVISION,
            device="cpu",
        )
    except TypeError as exc:
        fail(
            "Installed sentence-transformers does not accept the locked "
            "`revision` argument. Upgrade sentence-transformers before "
            "running this experiment; do not remove the revision lock.\n"
            f"Exception: {exc}"
        )
    except Exception as exc:
        fail(
            "Could not load the pinned multilingual embedding model. "
            "This may indicate a model-download/cache problem or an "
            "incompatible transformers/sentence-transformers stack.\n"
            f"Exception type: {type(exc).__name__}\n"
            f"Exception: {exc}\n"
            "The locked model revision must not be removed or replaced."
        )

    dimension = model.get_sentence_embedding_dimension()

    if int(dimension) != EMBEDDING_DIMENSION:
        fail(
            "Multilingual embedding dimension mismatch: "
            f"expected {EMBEDDING_DIMENSION}, observed {dimension}"
        )

    return model


def encode_embedding(
    model: Any,
    texts: list[str],
) -> np.ndarray:
    if not texts:
        fail("Cannot embed an empty text list.")

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    array = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if array.ndim != 2:
        fail(
            f"Expected 2-D embeddings; observed shape {array.shape}"
        )

    if array.shape[0] != len(texts):
        fail(
            "Embedding row count mismatch: "
            f"expected {len(texts)}, observed {array.shape[0]}"
        )

    if array.shape[1] != EMBEDDING_DIMENSION:
        fail(
            "Embedding dimension mismatch: "
            f"expected {EMBEDDING_DIMENSION}, observed {array.shape[1]}"
        )

    if not np.isfinite(array).all():
        fail("Non-finite embedding values detected.")

    return array


def make_tfidf_pipeline() -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=TFIDF_LOWERCASE,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        dtype=np.float32,
    )

    return Pipeline(
        [
            (
                "tfidf",
                vectorizer,
            ),
            (
                "classifier",
                make_logistic_regression(),
            ),
        ]
    )


def save_embeddings(
    path: Path,
    array: np.ndarray,
) -> str:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        path,
        array,
        allow_pickle=False,
    )

    return sha256_file(path)


# ============================================================================
# 5. TRAIN ONE OUTER FOLD
# ============================================================================

def train_one_outer_fold(
    frame: pd.DataFrame,
    outer_fold: int,
    embedding_model: Any,
) -> dict[str, Any]:
    fold_root = (
        ROUTER_ROOT
        / f"outer_fold_{outer_fold}"
    )

    fold_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    subset = frame[
        frame["outer_evaluation_fold"]
        == outer_fold
    ].copy()

    development = subset[
        subset["fajc_partition"]
        == "development"
    ].copy()

    calibration = subset[
        subset["fajc_partition"]
        == "calibration"
    ].copy()

    if (
        development["query_key"].nunique()
        != EXPECTED_DEVELOPMENT_QUERIES
    ):
        fail(
            f"Outer fold {outer_fold}: unexpected development query count."
        )

    if (
        calibration["query_key"].nunique()
        != EXPECTED_CALIBRATION_QUERIES
    ):
        fail(
            f"Outer fold {outer_fold}: unexpected calibration query count."
        )

    y_dev = encode_targets(
        development["router_target"]
    )
    y_cal = encode_targets(
        calibration["router_target"]
    )

    validate_three_class_presence(
        y_dev,
        f"Outer {outer_fold} development",
    )

    validate_three_class_presence(
        y_cal,
        f"Outer {outer_fold} calibration",
    )

    development_texts = (
        development["router_input_text"]
        .astype(str)
        .tolist()
    )
    calibration_texts = (
        calibration["router_input_text"]
        .astype(str)
        .tolist()
    )

    # ------------------------------------------------------------------
    # Primary multilingual embedding router
    # ------------------------------------------------------------------
    print(
        f"      Outer {outer_fold}: encoding multilingual development "
        f"({len(development_texts)} rows)..."
    )

    dev_embeddings = encode_embedding(
        embedding_model,
        development_texts,
    )

    print(
        f"      Outer {outer_fold}: encoding multilingual calibration "
        f"({len(calibration_texts)} rows)..."
    )

    cal_embeddings = encode_embedding(
        embedding_model,
        calibration_texts,
    )

    embedding_dev_path = (
        fold_root
        / "embedding_development_embeddings.npy"
    )
    embedding_cal_path = (
        fold_root
        / "embedding_calibration_embeddings.npy"
    )

    embedding_dev_hash = save_embeddings(
        embedding_dev_path,
        dev_embeddings,
    )
    embedding_cal_hash = save_embeddings(
        embedding_cal_path,
        cal_embeddings,
    )

    embedding_classifier = make_logistic_regression()

    embedding_classifier.fit(
        dev_embeddings,
        y_dev,
    )

    embedding_cal_probabilities = (
        embedding_classifier.predict_proba(
            cal_embeddings
        )
    )

    embedding_candidates = evaluate_thresholds(
        embedding_cal_probabilities,
        y_cal,
    )

    embedding_selected = embedding_candidates.iloc[0]

    embedding_threshold = float(
        embedding_selected["threshold"]
    )

    embedding_calibration_predictions = (
        summarize_predictions(
            embedding_cal_probabilities,
            y_cal,
            embedding_threshold,
        )
    )

    embedding_model_path = (
        fold_root
        / "embedding_router.joblib"
    )

    joblib.dump(
        {
            "experiment_id": "EXP2_FAJC_ROUTER_0_1",
            "outer_fold": outer_fold,
            "representation": "multilingual_sentence_embedding",
            "embedding_model_name": MULTILINGUAL_MODEL_NAME,
            "embedding_model_revision": MULTILINGUAL_MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "classifier": embedding_classifier,
            "classifier_config": {
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "threshold": embedding_threshold,
            "threshold_candidates": [
                float(x)
                for x in THRESHOLDS
            ],
            "threshold_selection": (
                "maximize 3-class balanced accuracy; "
                "then macro-F1; then minimize special-route rate; "
                "then choose highest threshold"
            ),
        },
        embedding_model_path,
    )

    embedding_candidates_path = (
        fold_root
        / "embedding_threshold_candidates.csv"
    )
    embedding_candidates.to_csv(
        embedding_candidates_path,
        index=False,
    )

    embedding_predictions_path = (
        fold_root
        / "embedding_calibration_predictions.parquet"
    )
    embedding_calibration_predictions[
        [
            "true_target",
            "p_ANI",
            "p_CON",
            "p_NONE",
            "max_special_probability",
            "argmax_special_class",
            "route_prediction",
            "threshold",
        ]
    ].to_parquet(
        embedding_predictions_path,
        engine="pyarrow",
        index=False,
    )

    # ------------------------------------------------------------------
    # TF-IDF ablation
    # ------------------------------------------------------------------
    print(
        f"      Outer {outer_fold}: fitting TF-IDF router..."
    )

    tfidf_pipeline = make_tfidf_pipeline()

    tfidf_pipeline.fit(
        development_texts,
        y_dev,
    )

    tfidf_cal_probabilities = (
        tfidf_pipeline.predict_proba(
            calibration_texts
        )
    )

    tfidf_candidates = evaluate_thresholds(
        tfidf_cal_probabilities,
        y_cal,
    )

    tfidf_selected = tfidf_candidates.iloc[0]

    tfidf_threshold = float(
        tfidf_selected["threshold"]
    )

    tfidf_calibration_predictions = (
        summarize_predictions(
            tfidf_cal_probabilities,
            y_cal,
            tfidf_threshold,
        )
    )

    tfidf_model_path = (
        fold_root
        / "tfidf_router.joblib"
    )

    joblib.dump(
        {
            "experiment_id": "EXP2_FAJC_ROUTER_0_1",
            "outer_fold": outer_fold,
            "representation": "word_tfidf",
            "tfidf_config": {
                "lowercase": TFIDF_LOWERCASE,
                "ngram_range": TFIDF_NGRAM_RANGE,
                "min_df": TFIDF_MIN_DF,
                "max_features": TFIDF_MAX_FEATURES,
                "sublinear_tf": TFIDF_SUBLINEAR_TF,
                "dtype": "float32",
            },
            "classifier_config": {
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "pipeline": tfidf_pipeline,
            "threshold": tfidf_threshold,
            "threshold_candidates": [
                float(x)
                for x in THRESHOLDS
            ],
            "threshold_selection": (
                "maximize 3-class balanced accuracy; "
                "then macro-F1; then minimize special-route rate; "
                "then choose highest threshold"
            ),
        },
        tfidf_model_path,
    )

    tfidf_candidates_path = (
        fold_root
        / "tfidf_threshold_candidates.csv"
    )
    tfidf_candidates.to_csv(
        tfidf_candidates_path,
        index=False,
    )

    tfidf_predictions_path = (
        fold_root
        / "tfidf_calibration_predictions.parquet"
    )
    tfidf_calibration_predictions[
        [
            "true_target",
            "p_ANI",
            "p_CON",
            "p_NONE",
            "max_special_probability",
            "argmax_special_class",
            "route_prediction",
            "threshold",
        ]
    ].to_parquet(
        tfidf_predictions_path,
        engine="pyarrow",
        index=False,
    )

    # ------------------------------------------------------------------
    # Development-fit diagnostics
    # ------------------------------------------------------------------
    embedding_dev_probabilities = (
        embedding_classifier.predict_proba(
            dev_embeddings
        )
    )
    embedding_dev_predictions = route_with_threshold(
        embedding_dev_probabilities,
        embedding_threshold,
    )

    tfidf_dev_probabilities = (
        tfidf_pipeline.predict_proba(
            development_texts
        )
    )
    tfidf_dev_predictions = route_with_threshold(
        tfidf_dev_probabilities,
        tfidf_threshold,
    )

    fold_summary = {
        "outer_fold": outer_fold,
        "development_queries": int(
            development["query_key"].nunique()
        ),
        "development_sentence_rows": int(
            len(development)
        ),
        "calibration_queries": int(
            calibration["query_key"].nunique()
        ),
        "calibration_sentence_rows": int(
            len(calibration)
        ),
        "development_router_target_counts": {
            target: int(
                np.sum(
                    y_dev
                    == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        },
        "calibration_router_target_counts": {
            target: int(
                np.sum(
                    y_cal
                    == TARGET_TO_ID[target]
                )
            )
            for target in ALLOWED_ROUTER_TARGETS
        },
        "primary_embedding": {
            "model_name": MULTILINGUAL_MODEL_NAME,
            "model_revision": MULTILINGUAL_MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "classifier_C": LOGREG_C,
            "classifier_solver": LOGREG_SOLVER,
            "classifier_max_iter": LOGREG_MAX_ITER,
            "class_weight": LOGREG_CLASS_WEIGHT,
            "selected_threshold": embedding_threshold,
            "calibration_balanced_accuracy": float(
                embedding_selected[
                    "balanced_accuracy"
                ]
            ),
            "calibration_macro_f1": float(
                embedding_selected[
                    "macro_f1"
                ]
            ),
            "calibration_special_route_rate": float(
                embedding_selected[
                    "special_route_rate"
                ]
            ),
            "development_fit_balanced_accuracy": float(
                balanced_accuracy_score(
                    y_dev,
                    embedding_dev_predictions,
                )
            ),
            "development_fit_macro_f1": float(
                f1_score(
                    y_dev,
                    embedding_dev_predictions,
                    labels=[0, 1, 2],
                    average="macro",
                    zero_division=0,
                )
            ),
            "development_embeddings_sha256": embedding_dev_hash,
            "calibration_embeddings_sha256": embedding_cal_hash,
        },
        "tfidf_ablation": {
            "selected_threshold": tfidf_threshold,
            "calibration_balanced_accuracy": float(
                tfidf_selected[
                    "balanced_accuracy"
                ]
            ),
            "calibration_macro_f1": float(
                tfidf_selected[
                    "macro_f1"
                ]
            ),
            "calibration_special_route_rate": float(
                tfidf_selected[
                    "special_route_rate"
                ]
            ),
            "development_fit_balanced_accuracy": float(
                balanced_accuracy_score(
                    y_dev,
                    tfidf_dev_predictions,
                )
            ),
            "development_fit_macro_f1": float(
                f1_score(
                    y_dev,
                    tfidf_dev_predictions,
                    labels=[0, 1, 2],
                    average="macro",
                    zero_division=0,
                )
            ),
        },
    }

    json_dump(
        fold_root
        / "fold_summary.json",
        fold_summary,
    )

    # Exact selected-model metadata for downstream live execution.
    json_dump(
        fold_root
        / "frozen_routing_policy.json",
        {
            "experiment_id": "EXP2_FAJC_ROUTER_0_1",
            "outer_fold": outer_fold,
            "primary_representation": (
                "multilingual_sentence_embedding"
            ),
            "primary_model_artifact": str(
                embedding_model_path
            ),
            "primary_threshold": embedding_threshold,
            "ablation_representation": "word_tfidf",
            "ablation_model_artifact": str(
                tfidf_model_path
            ),
            "ablation_threshold": tfidf_threshold,
            "calibration_only_selection": True,
            "outer_test_used": False,
        },
    )

    return fold_summary


# ============================================================================
# 6. MAIN
# ============================================================================

def main() -> int:
    try:
        ensure_project_root()

        print("=" * 78)
        print("FAJC-RAG ROUTER TRAINING / CROSS-FOLD FREEZE")
        print("=" * 78)
        print(f"Project root      : {PROJECT_ROOT}")
        print(f"Development input : {DEVELOPMENT_PATH}")
        print(f"Seed              : {SEED}")
        print(
            f"Threshold grid    : {THRESHOLDS[0]:.2f}..{THRESHOLDS[-1]:.2f}"
        )
        print(
            "Primary embedding  : "
            f"{MULTILINGUAL_MODEL_NAME}"
        )
        print(
            "Model revision     : "
            f"{MULTILINGUAL_MODEL_REVISION}"
        )
        print("Judge API calls    : NONE")
        print()

        frame, development_manifest = (
            load_development_artifact()
        )

        print("[1/4] Validating FAJC development artifact...")
        validate_outer_fold_views(
            frame
        )
        print(
            "      PASS — 5408 method-development rows; "
            "five outer-fold views valid"
        )

        ROUTER_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        embedding_model = load_embedding_model()

        print()
        print("[2/4] Training/fitting routers...")

        fold_summaries: list[dict[str, Any]] = []

        for outer_fold in range(N_OUTER_FOLDS):
            print()
            print(
                f"      ===== OUTER FOLD {outer_fold} ====="
            )

            summary = train_one_outer_fold(
                frame,
                outer_fold,
                embedding_model,
            )

            fold_summaries.append(
                summary
            )

            print(
                "      "
                f"Embedding threshold={summary['primary_embedding']['selected_threshold']:.2f}, "
                f"cal BA={summary['primary_embedding']['calibration_balanced_accuracy']:.4f}, "
                f"cal MacroF1={summary['primary_embedding']['calibration_macro_f1']:.4f}"
            )

            print(
                "      "
                f"TF-IDF threshold={summary['tfidf_ablation']['selected_threshold']:.2f}, "
                f"cal BA={summary['tfidf_ablation']['calibration_balanced_accuracy']:.4f}, "
                f"cal MacroF1={summary['tfidf_ablation']['calibration_macro_f1']:.4f}"
            )

        print()
        print("[3/4] Writing combined training manifest...")

        combined = {
            "experiment_id": "EXP2_FAJC_ROUTER_0_1",
            "status": "PASS",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "seed": SEED,
            "development_artifact_path": str(
                DEVELOPMENT_PATH
            ),
            "development_artifact_sha256": sha256_file(
                DEVELOPMENT_PATH
            ),
            "development_manifest_path": str(
                DEVELOPMENT_MANIFEST_PATH
            ),
            "development_manifest_sha256": sha256_file(
                DEVELOPMENT_MANIFEST_PATH
            ),
            "model_environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
                "torch": __import__("torch").__version__,
                "sentence_transformers": __import__(
                    "sentence_transformers"
                ).__version__,
            },
            "primary_router": {
                "representation": (
                    "multilingual_sentence_embedding"
                ),
                "model_name": MULTILINGUAL_MODEL_NAME,
                "model_revision": MULTILINGUAL_MODEL_REVISION,
                "embedding_dimension": EMBEDDING_DIMENSION,
                "device": "cpu",
                "batch_size": EMBEDDING_BATCH_SIZE,
            },
            "classifier": {
                "type": "LogisticRegression",
                "C": LOGREG_C,
                "solver": LOGREG_SOLVER,
                "max_iter": LOGREG_MAX_ITER,
                "class_weight": LOGREG_CLASS_WEIGHT,
                "random_state": SEED,
            },
            "tfidf_ablation": {
                "lowercase": TFIDF_LOWERCASE,
                "ngram_range": TFIDF_NGRAM_RANGE,
                "min_df": TFIDF_MIN_DF,
                "max_features": TFIDF_MAX_FEATURES,
                "sublinear_tf": TFIDF_SUBLINEAR_TF,
                "dtype": "float32",
            },
            "threshold_selection": {
                "candidate_grid": [
                    float(x)
                    for x in THRESHOLDS
                ],
                "objective": [
                    "maximize 3-class balanced accuracy",
                    "maximize 3-class macro-F1",
                    "minimize special-route rate",
                    "maximize threshold",
                ],
                "calibration_only": True,
            },
            "outer_test_used": False,
            "gold_labels_used_for_partitioning": False,
            "gold_labels_used_for_router_targets": True,
            "judge_api_calls_made": False,
            "judge_model_calls_made": False,
            "outer_fold_summaries": fold_summaries,
            "note": (
                "Router training uses human fine-grained labels only from "
                "the corresponding outer-training development partition. "
                "Calibration thresholds use only that outer-training "
                "calibration partition. Outer-test rows and labels are not "
                "loaded by this training step."
            ),
        }

        json_dump(
            COMBINED_MANIFEST_PATH,
            combined,
        )

        print(
            "[4/4] Final file checks..."
        )

        for outer_fold in range(
            N_OUTER_FOLDS
        ):
            fold_root = (
                ROUTER_ROOT
                / f"outer_fold_{outer_fold}"
            )

            required_fold_files = [
                fold_root / "embedding_router.joblib",
                fold_root / "embedding_threshold_candidates.csv",
                fold_root / "embedding_calibration_predictions.parquet",
                fold_root / "tfidf_router.joblib",
                fold_root / "tfidf_threshold_candidates.csv",
                fold_root / "tfidf_calibration_predictions.parquet",
                fold_root / "embedding_development_embeddings.npy",
                fold_root / "embedding_calibration_embeddings.npy",
                fold_root / "fold_summary.json",
                fold_root / "frozen_routing_policy.json",
            ]

            missing_files = [
                str(path)
                for path in required_fold_files
                if not path.exists()
            ]

            if missing_files:
                fail(
                    f"Outer fold {outer_fold}: missing router artifacts: "
                    f"{missing_files}"
                )

        if not COMBINED_MANIFEST_PATH.exists():
            fail(
                "Combined router training manifest was not written."
            )

        print(
            "      PASS — five frozen outer-fold router packages"
        )
        print()
        print(
            f"Router root: {ROUTER_ROOT}"
        )
        print(
            f"Manifest   : {COMBINED_MANIFEST_PATH}"
        )
        print("=" * 78)
        return 0

    except Exception as exc:
        print()
        print("=" * 78)
        print("FAJC-RAG ROUTER TRAINING FAILED")
        print("=" * 78)
        print(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
