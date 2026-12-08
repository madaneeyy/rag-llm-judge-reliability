# Test-fold (outer-test) pipeline

These scripts produced and audited everything on the held-out test folds: NLI features, routes and specialist
verdicts. Run them from the repository root, e.g. `python scripts/outer_test/<name>.py`. Outputs are in
`experiments/runs/fajc_rag/outer_test_*`.

Each step was followed by an independent audit before the next step started. Most scripts refuse to overwrite their
own outputs or audit reports, so re-running them now stops with an "already exists" or preflight message. That is
intended. None of them needs to be run to reproduce the paper's numbers.

## Order of execution

| Step | Script | Output |
|---|---|---|
| 1. Read-only preflight checks | `fajc_outer_test_input_preflight.py`, `fajc_heldout_preflight_inventory.py`, `fajc_heldout_source_policy_audit_v2.py` | Printed only |
| 2. Read-only contract inspections | `fajc_nli_extractor_contract_inspection.py`, `fajc_nli_extractor_deep_contract.py`, `fajc_frozen_router_contract_inspection.py`, `fajc_heldout_verifier_contract_inspection.py` | Printed only |
| 3. NLI features | `fajc_outer_test_nli_extract_v1_2.py` → audit `fajc_outer_test_nli_independent_audit_v1_2.py` | `outer_test_nli_features_v1_2/` |
| 4. Routing with the frozen routers | `fajc_outer_test_route_v1_2_fixed.py` → audit `fajc_outer_test_routing_independent_audit_v1_2.py` | `outer_test_routing_v1_2/` |
| 5. Specialist verdicts on routed sentences | `fajc_heldout_verifier_runner_v1_2.py` (`--judge-id … --verifier ani\|con --run`); `fajc_run_all_con_batches_v1_2.ps1` ran the CON calls in batches | `outer_test_verifiers_v1_2/` |
| 6. Specialist audits | `fajc_outer_test_verifier_independent_audit_v1_2.py` (ANI), `fajc_con_outer_test_independent_audit_v1_0.py` (CON) | `outer_test_verifier_audits_v1_2/` |
| 7. Evaluation | `fajc_outer_test_evaluation_v1_0.py` (repository root) | `outer_test_evaluation_v1_0/` |

## Superseded versions

Kept because they are part of the record; not used for any output.

| Script | Replaced by |
|---|---|
| `fajc_heldout_source_policy_audit.py` | `fajc_heldout_source_policy_audit_v2.py` (the first version stops with an error) |
| `fajc_outer_test_route_v1_2.py` | `fajc_outer_test_route_v1_2_fixed.py`, which wrote the routing artifact (see `created_by` in `routing_manifest.json`) |

## Re-running inference

Steps 3 and 5 call models. Step 3 needs the packages in `requirements-inference.txt` and downloads the pinned NLI
model. Step 5 needs Ollama with Qwen3-8B for the local judge, and Gemini and Groq API keys in `.env` for the hosted
judges.
