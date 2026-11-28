# Independent statistical review v1.1: validation protocol

**Status:** prepared for review. **No real-label analysis has been run.** `--run` and `--compare` are approval-gated and have not been executed.

## Part A: what v1.1 changes, and what it does not

### A.1 Purpose
v1.1 closes the freeze-integrity weakness found in the v1.0 review:
- **Locks checked in v1.0:** `freeze_ok()` verified only the script and protocol hashes. `--run` compared the rebuilt identity table with the value stored in `preflight_report.json`.
- **Gap left open:** nothing re-verified that report, or any raw input, against frozen hashes.

### A.2 Changes (complete list; see `v1_0_to_v1_1.diff`)
1. **Freeze verification.** `freeze_problems()` / `freeze_ok()` now require every item below to match `freeze_manifest_v1_1.json`, and `--run`, `--compare` and `--compare-schema` refuse on any mismatch:
   - **(a) Script:** SHA-256 of `independent_review_v1_1.py`.
   - **(b) Protocol:** SHA-256 of this protocol.
   - **(c) Self-test report:** SHA-256 of `selftest_report_v1_1.json`. Its status must be PASS and it must have been produced by this exact script.
   - **(d) Preflight report:** SHA-256 of the **frozen v1.0** `preflight_report.json`. It must equal the v1.0 anchor `b627db41…`, its status must be PASS, and it must have been produced by the frozen v1.0 script `219a0297…`.
   - **(e) Identity-table hash.** These three must all agree and equal `cc689c15…`:
     - the preflight report's value;
     - the v1.1 manifest's value;
     - the v1.0 freeze manifest's value.
   - **(f) Source inputs:** SHA-256 of every file `build_identity()` reads at run time, plus the contract documents, 32 files in total. That is the canonical, assignments and routing parquets; the routing manifest; the routing, NLI, ANI and CON audits; the contract JSON, MD and erratum; 15 baseline JSONLs; and 6 specialist JSONLs. The recorded file set must equal the expected set exactly.
   - **(g) v1.0 anchor:** the v1.0 freeze manifest itself (`9dde0e52…`) is anchored.
2. **Run identity check.** `--run` rebuilds the identity table from raw inputs and refuses unless its hash equals the preflight value, the v1.1 manifest value and the frozen v1.0 constant.
3. **Preflight disabled.** `--preflight` refuses. v1.1 **reuses** the frozen v1.0 preflight report, read-only, so preparing v1.1 needs **no further gold-label access**.
4. **New mode.** `--verify-freeze` performs the hash-only verification above. It parses no data file and reads no label values.
5. **File names.** v1.1 writes `selftest_report_v1_1.json`, `freeze_manifest_v1_1.json`, `run_results.json` and `comparison_report.json`, all in this directory only.

### A.3 Unchanged (verified by AST comparison against v1.0: 121 top-level definitions and constants are byte-identical)
- Estimands and every metric definition, including the zero-denominator rule.
- Identity reconstruction (`build_identity`) and REPLACE_V1 composition.
- Fold-stratified query-cluster bootstrap and the context-group sensitivity analysis.
- Paired within-cluster permutation test and the p-value formula.
- Holm families, clustered and exact McNemar, effective n.
- Seeds (42 / 43), B (10,000 contract; 100,000 large), the pre-declared extra seeds (1001–1020 / 2001–2020) and chunking.
- Percentile CI method.
- Every comparison tolerance and verdict rule in Part B §7.

The only changes are the six definitions named in A.2 (three path constants, `freeze_ok`, `do_freeze`, `main`) and the added constants and functions.

### A.4 Procedural deviation carried forward
`../gap2_independent_statistical_review/PROCEDURAL_DEVIATION_001_gold_label_access.md` records the deviation.
- **What happened:** the v1.0 preflight read `gold_factuality` / `gold_fine_grained_factuality` and computed the 986 / 366 class counts. It also joined the gold columns with the predictions in memory, persisting only the table hash. No metric was computed. All of this happened before the user approved real-label analysis.
- **Status:** the user accepted it as a disclosed deviation. Its hash is recorded in the v1.1 manifest.

### A.5 Execution sequence (each step after the first needs explicit user approval)
1. **Preparation (done):** `--selftest` (synthetic only), `--freeze`, `--verify-freeze`, plus negative tamper tests on copies outside the repository.
2. **`--run --approved-by-user`:** first gold-label analysis under v1.1.
3. **`--compare --approved-by-user`:** comparison with the existing evaluation outputs.

---

## Part B: v1.0 protocol (verbatim, unchanged; v1.0 SHA-256 `bfe9cbcf0efa5bd77b2884dcb2c34500e7e9ff0c3cb800296034ce97ed79007e`)

In Part B, "v1.0", `validation_protocol.md` and `freeze_manifest.json` refer to the v1.0 artifacts. For execution, the v1.1 equivalents named in Part A apply.

# Independent statistical review v1.0: validation protocol

**Object under review:** the FAJC-RAG outer-test evaluation run under `FAJC_RAG_OUTER_TEST_EVALUATION_CONTRACT_V1_0`.
**Implementation:** `independent_review_v1_0.py`, in this directory.
**Status at freeze:** built, self-tested on synthetic data, and structurally preflighted on real inputs. **No metric has been computed on real data, and no existing result has been read.**

## 0. Independence and access record

- **Read from the evaluation directory:** only `evaluation_contract.json`, `evaluation_contract.md` and `contract_erratum.md`.
- **Never opened:**
  - the existing evaluator (`fajc_outer_test_evaluation_v1_0.py`)
  - any other file in its output directory
  - `README.md`
  - anything under `reports/`
  - `scripts/27_consolidate_baseline_analysis*.py`
- **Raw inputs opened:**
  - canonical parquet
  - split assignments
  - routing parquet and routing manifest
  - baseline and specialist JSONL files and the specialist manifests (schema only)
  - the routing, NLI-feature and ANI/CON verifier audit JSONs (status fields only)
- **Preflight scope:** it computed structural facts only. It made no prediction-versus-gold comparison. The gold label value set and its counts were confirmed against the contract (986 / 366).
- **Run gating:** `--run`, `--compare` and `--compare-schema` all refuse to run unless both conditions hold:
  1. `freeze_manifest.json` exists, and both the script SHA-256 and the protocol SHA-256 match it;
  2. `--approved-by-user` is passed.
- **Identity-table check:** `--run` rebuilds the identity table and refuses to continue if its SHA-256 differs from the one recorded by the frozen preflight (`cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c`).
- **Write scope:** all writes are confined to this directory (a path guard is enforced and self-tested). No network calls are made.

## 1. Data reconstruction (identical in `--preflight` and `--run`)

| Item | Rule |
|---|---|
| Sentence key | `(language, query_id, sentence_id)`. `language` is `str.strip().upper()`. `query_id` is kept as the stored string and never coerced. `sentence_id` must be a JSON int: `type(x) is int`, so bool, float and str are rejected. |
| Fold | `outer_fold` from `splits/memerag_ext_nested_assignments.parquet`, joined many-to-one on `(language, query_id)`. |
| Clusters | `query_key` (750). `context_group_id` (736), compared as a string because the routing parquet stores a string and the split stores an int. |
| Gold | `gold_factuality`, mapped Not Supported → 0, Supported → 1. Positive class for the cell layout is Supported. Metrics are reported for both classes. |
| Baseline success | `record_type == 'baseline_judgment'`. Qwen also requires `status == 'success'`. Additional check: no success record carries a non-success `status`. Failure and event records are never counted as predictions. |
| Baseline required fields | `prompt_version == baseline-factuality-v1`, `seed == 42` (int), provider/model/judge_id as listed in the contract, record `outer_fold` equal to the file fold and the split fold. |
| Specialist success | `record_type == 'fajc_outer_test_verifier_judgment'` and `status == 'success'`. |
| Specialist required fields | `prompt_version`, `schema_version`, `verifier`, `routing_decision`, `judge_id`, (provider, model) equal to the same judge's baseline, `outer_evaluation_fold` equal to the split fold, `query_key` and `context_group_id` equal to the split. SHA-256 of `input.system_instruction` must equal the contract's `prompt_instruction_sha256`. |
| Population | Each judge needs exactly one baseline success for every one of the 1,352 keys, and exactly one specialist success for every key routed to that verifier (411 ANI, 176 CON). Any missing, duplicate or unexpected key fails the run closed. No row is dropped or back-filled. |
| Composition REPLACE_V1 | `final = specialist verdict` if the route is ANI or CON, otherwise `final = vanilla verdict`, using the same judge. |
| Routing | Consumed as-is. Preflight also recomputes `max(p_ani, p_con) >= threshold → argmax` and checks the per-fold thresholds against the contract. |

**Preflight result:** PASS, 180/180 checks (details in `preflight_report.json`).

## 2. Metrics

All metrics are computed from confusion counts `[tn, fp, fn, tp]`, with Supported as class 1:

- accuracy
- balanced accuracy, defined as (recall_S + recall_NS)/2
- Cohen's κ, defined as (p_o − p_e)/(1 − p_e)
- per-class precision, recall and F1, with F1 = 2tp/(2tp+fp+fn)
- macro precision, macro recall (= BA) and macro F1
- supports and the confusion matrix

**Zero-denominator convention:** a ratio with a zero denominator is NaN. This differs from sklearn's `zero_division=0` only in degenerate cells. NaN replicates are counted and reported, and percentile CIs are taken over the finite replicates.

**Reported outputs:**

- **Pooled out-of-fold metrics:** each identity counted once (n = 1,352 per judge and system).
- **Per-fold metrics,** with fold n.
- **Unweighted fold means:** the mean of the 5 fold metrics. The fold-mean Δ is the mean of the 5 fold Δs.
- **Paired differences:** FAJC − vanilla.
- **Descriptive subgroups:** route, language and fine-grained category. Point estimates only, plus P(pred = Supported). These are not tested.
- **Transition counts:** verdict-change and correctness-transition counts.

## 3. Bootstrap confidence intervals

- **Method:** paired percentile cluster bootstrap, stratified by outer fold.
  - For each replicate and each fold f, draw m_f clusters of fold f with replacement (m_f = 150 for query clusters; 147/147/148/147/147 for context groups).
  - Cluster multiplicities w_k give each replicate's confusion counts as Σ_k w_k·C_k.
  - Denominators are therefore resampled row totals, not cluster counts. This is verified on synthetic data against sklearn applied to the expanded rows, with unequal cluster sizes.
- **Pairing and jointness:** in each replicate, one multiplicity vector is applied to both systems of all three judges. This preserves pairing and also yields the joint cross-judge bootstrap.
- **RNG:** `numpy.random.default_rng(seed)` (PCG64).
  - Processing is done in chunks of 10,000 replicates.
  - Within a chunk, folds are drawn in order 0..4 with `rng.integers(0, m_f, size=(nrep, m_f))`.
  - Because B = 100,000 is a multiple of the chunk size, its first 10,000 replicates are exactly the B = 10,000 run.
- **CI:** `numpy.percentile(·, [2.5, 97.5])` with the default linear interpolation.
- **Reported per judge:** CIs for vanilla, FAJC and Δ, for every metric in §2.
- **Cross-judge summary:** mean ΔBA across the 3 judges from the joint replicates, labelled **descriptive only**. Sentences are never pooled across judges as independent observations.
- **Sensitivity:** the same procedure with `context_group_id` clusters (primary endpoint; all metrics are also reported descriptively).
- **Contract settings:** B = 10,000, seed = 42.

## 4. Permutation tests

- **Procedure:** a two-sided paired cluster permutation test.
  - In each replicate, every query cluster independently swaps the vanilla and FAJC prediction vectors of all its rows, with probability 1/2.
  - Statistic: Δ* = metric(F*) − metric(A*).
  - p = (1 + #{|Δ*| ≥ |Δ_obs| − 1e-12}) / (1 + B).
  - The 1e-12 tie tolerance guards against floating-point noise on exactly tied, discrete statistics. The number of replicates within the tolerance band is reported.
- **Implementation:** A* = V + s·(F − V) and F* = F − s·(F − V) on cluster count matrices. This is verified against explicit row swapping. A full swap exchanges the systems exactly, and identical systems give p = 1.
- **Swap vectors:** one swap vector per replicate is shared by the three judges. The swap is not fold-stratified, because each swap is within a cluster.
- **Metrics tested:** BA (primary), κ, accuracy and macro-F1.
- **Contract settings:** B = 10,000, seed = 43.
- **Sensitivity:** the BA test is repeated with context-group blocks (same seed and B).
- **Holm step-down:** applied across the 3 judges, separately for each of the four families (ΔBA primary; Δκ, Δaccuracy and Δmacro-F1 secondary).
  - Adjusted p(i) = max_{l≤i} min(1, (m − l + 1)·p(l)).
  - A hypothesis is rejected if the adjusted p ≤ 0.05.
  - Verified against hand-worked examples and statsmodels.
- **Clustered McNemar (Durkalski 2003),** on query clusters (context groups also reported):
  - b_k counts rows where vanilla is correct and FAJC is wrong; c_k counts rows where vanilla is wrong and FAJC is correct.
  - X² = (Σb − Σc)² / Σ(b_k − c_k)², with df = 1, and p = χ²₁ survival function.
  - The statistic is undefined (NaN) if the denominator is 0.
  - Verified on a hand example: b = [2, 0, 1, 3], c = [0, 1, 1, 0] gives X² = 16/14.
- **Exact sentence-level McNemar** (diagnostic only; independence is violated): p = min(1, 2·BinomCDF(min(b, c); b + c, ½)). Verified against `scipy.stats.binomtest`.
- **Effective n:**
  - Kish cluster-size n_eff = (Σn_k)² / Σn_k².
  - Design effect of the paired correctness difference: DEFF = V_cluster / V_iid, where V_iid = s²/n and V_cluster = K/(K−1)·Σ_k(Σ_{i∈k}(d_i − d̄))²/n². Then n_eff = n/DEFF.
  - Reported with cluster counts. Descriptive only.

## 5. Stability study (pre-declared; no seed or result is selected by significance)

1. **Contract replication:** B = 10,000; bootstrap seed 42, permutation seed 43.
2. **Large B:** B = 100,000 with the same seeds, processed in 10 chunks of 10,000.
3. **Additional seeds:** 20 pre-declared pairs at B = 10,000, bootstrap seeds **1001–1020** paired one-to-one with permutation seeds **2001–2020**.

**For every p-value, Holm-adjusted p and CI endpoint, the study reports:**

- the contract-seed value
- all 20 extra-seed values, with min, max, mean and SD
- the B = 100,000 value
- for p-values, the binomial Monte Carlo SE, √(p(1−p)/B)

**Holm decisions:** any decision that differs from the contract-seed decision, in any extra seed or at B = 100,000, is listed.

**Reporting rule:** all 22 runs are reported. None is discarded or preferred.

## 6. Compute estimate

Measured by `--selftest` on synthetic data of the real size (1,352 rows, 750 query clusters, 736 context groups, 5 folds, 3 judges).

Each "full analysis" comprises:

- the query bootstrap and the context bootstrap (all metrics)
- the query permutation (4 metrics)
- the context permutation (BA)

| Run | Wall time | Peak traced memory |
|---|---|---|
| B = 10,000 | ≈ 0.9–1.3 s | ≈ 139 MB |
| B = 100,000 (chunked) | ≈ 11–13 s | ≈ 213 MB |
| Whole `--run` (1 + 20 runs at B = 10,000, plus 1 run at B = 100,000) | ≈ 30–45 s | < 0.5 GB |

**Feasibility of B = 100,000 (as the user requested): FEASIBLE.** Measured at about 11 s and about 213 MB peak traced memory, so it runs by default in `--run` (`--skip-large` exists only as a recorded escape hatch). The contract's B = 10,000 replication (seeds 42/43) and the 20 pre-declared extra seeds at B = 10,000 also run. The contract replication remains the comparison point for `--compare`. The B = 100,000 run is reported alongside it as the higher-precision replication.

Memory is bounded by the chunk size: the 10,000 × 750 multiplicity matrix takes about 60 MB. Stored replicate counts take about 20 MB at B = 100,000.

## 7. Comparison with the existing evaluation (`--compare`, after approval only)

**Reference files** (in the evaluation directory): `statistical_tests.json`, `per_judge_metrics.json` and `fold_metrics.json`.

**Matching:**

- Matching is automatic and value-blind. A reference leaf matches a quantity when its key path contains the judge id, a system alias and a metric alias, and contains no excluded token (CI, fold, subgroup or context tokens, as appropriate).
- Several distinct candidate values make the item **INCONCLUSIVE (ambiguous)**.
- No candidate makes the item **NOT_FOUND**. NOT_FOUND items are excluded from the component verdict, and a component with no found item is **INCONCLUSIVE**.
- If needed, `--compare-schema` writes the reference key paths with values redacted. A mapping file can then be written blind to values and passed with `--mapping`; its SHA-256 is recorded in the comparison report.

**Tolerances (pre-declared):**

| Component | Items | PASS | FAIL | INCONCLUSIVE |
|---|---|---|---|---|
| counts | n, supports (and confusion cells if matched) | exact equality | any difference | — |
| pooled_point_metrics | pooled vanilla/FAJC/Δ for accuracy, BA, κ, macro-P/R/F1 | \|Δ\| ≤ 1e-12; if the reference is stored with d < 15 decimals, \|Δ\| ≤ 0.5·10⁻ᵈ + 1e-12 | otherwise | — |
| fold_metrics | per-fold vanilla/FAJC/Δ | same as above | otherwise | — |
| mcnemar | clustered X² and p; exact sentence-level p | same as above (deterministic) | otherwise | — |
| bootstrap_cis | 2.5 % / 97.5 % endpoints of Δ per metric and judge | \|Δ\| ≤ 4√2·sd_seed | \|Δ\| > 8√2·sd_seed | between the two |
| permutation_tests | raw and Holm-adjusted p per family and judge | \|Δ\| ≤ 4·√(SE_mine² + SE_ref²) | \|Δ\| > 8·√(…) | between the two |
| holm_decisions | reject/not-reject per family and judge | decisions agree | decisions differ and neither adjusted p is within its PASS tolerance of 0.05 | decisions differ but one adjusted p is within its PASS tolerance of 0.05 (Monte Carlo boundary) |

**Notes on the Monte Carlo tolerances:**

- **CI endpoints:** sd_seed is the SD of that endpoint across the 20 pre-declared extra seeds at B = 10,000. Two independent Monte Carlo estimates differ with SD √2·sd_seed. The floor is 1e-9.
- **p-values:** SE = √(p(1−p)/B), with p clipped to [1/(B+1), 1 − 1/(B+1)] and B = 10,000 on both sides. If an item has no Monte Carlo tolerance, a mismatch becomes INCONCLUSIVE, not FAIL.

**Component verdict:**

- **FAIL** if any matched item fails.
- **PASS** if every matched item passes.
- **INCONCLUSIVE** otherwise.

**Overall verdict:**

- **FAIL** if any component fails.
- **PASS** if all components pass.
- **INCONCLUSIVE** otherwise.

**Discrepancies.** A discrepancy is any FAIL item or any ambiguous match. Investigation follows this order, and **neither result is ever edited**:

1. Confirm the identity tables agree: compare input hashes and the n/support counts.
2. Recompute the disputed quantity by a third path, for example sklearn on the expanded rows of a single replicate, or a direct hand count.
3. Check for a definitional difference:
   - zero-division convention
   - percentile interpolation
   - tie handling
   - Holm formula
   - cluster key, stratification or seed usage
   - rounding of the stored value
4. Record the cause in a separate discrepancy log in this directory.

Any code correction to this review is released as a new version (`v1_1`) with a new freeze. The v1.0 comparison report is retained unchanged.

## 8. Contract ambiguities resolved here (before any metric)

1. **Undefined ratios:** NaN, with the number of non-finite replicates reported (contract §14 asks for it). sklearn's `zero_division=0` differs only in degenerate cells.
2. **Percentile method:** linear interpolation (numpy default). The contract does not specify one, and any difference is covered by the Monte Carlo tolerance.
3. **Permutation ties:** `>=` with a 1e-12 tolerance. The count of replicates inside the tolerance band is reported.
4. **Permutation stratification:** none. Swaps are within clusters, and clusters nest within folds. The contract's "stratified by fold" wording applies to the bootstrap.
5. **Context-group sensitivity:** fold-stratified. The preflight verified that every context group lies wholly inside one fold. It covers the bootstrap CI (all metrics; ΔBA is the primary sensitivity endpoint) and the ΔBA permutation test.
6. **Shared random draws:** one bootstrap multiplicity vector, and one swap vector, per replicate across judges.
7. **Instruction hash:** the contract's `prompt_instruction_sha256` is read as SHA-256 of the UTF-8 encoding of `input.system_instruction`. It matched for all specialist success records.
8. **Non-Qwen baseline success:** `record_type` alone, as the contract states. The check that no success record carries a non-success `status` was added and passed.
9. **Fold-mean Δ:** the mean of the fold Δs, which equals the difference of the fold means.
10. **macro_recall** equals BA for binary labels. It is reported for completeness, not as an independent check.
11. **Contract `frozen_utc`:** ignored, as the erratum instructs. It does not affect any computation.
12. **Out of scope here:** the cost section (§18), APE-RAG (§19) and the fine-grained exploratory CIs. Fine-grained categories get only descriptive point estimates.
