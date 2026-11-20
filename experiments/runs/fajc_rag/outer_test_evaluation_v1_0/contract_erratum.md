# Erratum to the FAJC-RAG outer-test evaluation contract v1.0

Written: 2026-11-20, after the evaluation had been run. This file corrects how the contract's provenance is documented. It does **not** change the contract, the evaluation methods, the predictions or any numerical result.

`evaluation_contract.json` (SHA-256 `d48b5946f2658c67bf133ed709f556aa9a339007d4845f1af24472a2689a77bb`) and `evaluation_contract.md` (SHA-256 `ea3622496ea554646f532a440fc421b073ad4929162a2dd4e69c17fe3c02772e`) are kept unchanged on purpose. Editing them after results exist would itself be a post-results change.

## 1. `frozen_utc` is inaccurate

The contract contains `"frozen_utc": "2026-11-20T00:00:00Z"`. This value is a **placeholder** typed when the contract was written. It is not the real freeze time, and it makes the contract look about 11.8 hours older than it is. Ignore this field.

## 2. Recorded chronology (UTC, 2026-11-20)

| Time | Event | Evidence |
|---|---|---|
| 11:33:55 | `research_architecture.md` written (Stage 1; identifies the composition rule as unresolved) | filesystem timestamp |
| between 11:33:55 and 11:46:44 | The three methodological decisions below were confirmed by the user | conversation order: the decisions were requested after the architecture document and before the contract was written |
| **11:46:44** | `evaluation_contract.json` written; it has not been modified since | filesystem timestamp; the hash above equals the `contract_sha256` in `evaluation_manifest.json` |
| 11:47:00 | `evaluation_contract.md` written | filesystem timestamp |
| 11:52:36 | Preflight run (integrity checks only; no metrics) | creation time of `data_integrity_report.json` |
| **≈11:53:05** | **First `--run`: the first computation of any outer-test metric** | creation time of the first-run metric files |
| 11:53:43 | Evaluator edited: report wording only (one limitation added, interpretation section expanded, a version-string expression simplified). No metric, test or data-handling code changed | filesystem timestamp |
| 11:53:45–11:53:51 | Second `--run` (see section 5) | `started_utc` / `created_utc` in `evaluation_manifest.json` |

**Decisions confirmed before the contract was written and before any scoring:**
1. Composition rule `REPLACE_V1`.
2. Cluster unit: `query_key`, resampled within outer fold, with a `context_group_id` sensitivity analysis.
3. Primary endpoint: ΔBA per judge with Holm adjustment across the 3 judges; Δκ, Δaccuracy and Δmacro-F1 as separate secondary Holm×3 families.

**Limits of this evidence.** Filesystem timestamps and the conversation order support this chronology. They are **not** independent cryptographic proof: timestamps can be changed, and nothing was signed or committed to an external timestamping service at freeze time.

## 3. Origin of the REPLACE_V1 policy

`REPLACE_V1` is a **user-approved evaluation policy (policy_origin: USER_APPROVED_EVALUATION_POLICY)**. It is not a rule documented in the original repository. No pre-existing repository file (`.py`, `.md`, `.json`, `.yaml`, `.ps1`) specifies how the specialist and vanilla verdicts are combined.

The rule:
- ANI- or CON-routed sentences take the same judge's specialist verdict.
- NONE-routed sentences keep the same judge's vanilla verdict.

The user chose it from the candidate rules after reviewing the repository evidence and before any outer-test metric was computed. The alternative "veto/OR" rule was not evaluated. Any later analysis of it must be labelled post hoc.

## 4. Later report-wording changes

After this erratum was approved, the report generator's wording was revised in two places:
- the latency limitation now states only that the Qwen runs used different hosts, so the latency difference cannot reliably be attributed to the method;
- the Gemini accuracy-versus-balanced-accuracy note is now purely descriptive.

Statistical methods, metric definitions, seeds, replicate counts, predictions and all machine-readable metric outputs were checked as byte-identical before and after the regeneration.

## 5. The first scoring run's manifest was overwritten

The second `--run` at 11:53:45 overwrote every output of the first run (≈11:53:05), including its `evaluation_manifest.json`. No copy of the first run's manifest, or of the evaluator version it used, was kept. As a result:
- the evaluator hash recorded for the first run cannot be reconstructed;
- the claim that the first and second runs gave identical primary results rests on the console output in the working session, not on a preserved artifact.

**The retained output, as regenerated after this erratum, is the authoritative result.** Its `evaluation_manifest.json` records the evaluator hash, the contract hash, all input hashes and all output hashes.
