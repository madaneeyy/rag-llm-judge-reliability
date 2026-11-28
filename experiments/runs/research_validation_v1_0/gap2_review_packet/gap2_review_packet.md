# Gap 2 review packet (verbatim extracts, generated read-only)

Source hashes at extraction: script `219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec`, protocol `bfe9cbcf0efa5bd77b2884dcb2c34500e7e9ff0c3cb800296034ce97ed79007e`, freeze manifest `9dde0e52a3cb988fee89c73deea672c04923fb95a4f39183c1412d23725c6bf4`, selftest `a1b26b8c0ee86d3326aa7ca3e854ee661074861540adf1e39379696464b43a79`, preflight `b627db418b6a3bc58fd76cd1f881197b0f35527c76d58f1172136960ad9777c7`. Nothing in the frozen directory was modified. Contents: the complete protocol, then code (constants; metrics and resampling engines; data loading and identity hash; array preparation and summaries; stability; tolerances; freeze and approval guard), then both reports.

## 1. validation_protocol.md (complete, verbatim)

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

## 2. Implementation extracts

### Locked constants (`independent_review_v1_0.py` lines 77–127)

```python
   77  GOLD_COL = "gold_factuality"
   78  FINE_COL = "gold_fine_grained_factuality"
   79  LABELS = ("Not Supported", "Supported")
   80  LABEL_TO_INT = {"Not Supported": 0, "Supported": 1}
   81  EXPECTED_GOLD_COUNTS = {"Supported": 986, "Not Supported": 366}
   82  N_SENT = 1352
   83  N_QUERIES = 750
   84  N_CONTEXT_GROUPS = 736
   85  FOLDS = (0, 1, 2, 3, 4)
   86  EXPECTED_ROWS_PER_FOLD = {0: 274, 1: 277, 2: 271, 3: 261, 4: 269}
   87  EXPECTED_QUERIES_PER_FOLD = 150
   88  EXPECTED_ROUTES = {"ANI": 411, "CON": 176, "NONE": 765}
   89  FROZEN_THRESHOLDS = {0: 0.52, 1: 0.34, 2: 0.40, 3: 0.38, 4: 0.36}
   90  ROUTING_MANIFEST_STATUS = "OUTER_TEST_ROUTING_AUDITED_PASS"
   91  
   92  JUDGES = {
   93      "local_qwen3_8b": {"provider": "ollama", "model": "qwen3:8b"},
   94      "gemini_3_5_flash_lite": {"provider": "google_gemini", "model": "gemini-3.5-flash-lite"},
   95      "groq_gpt_oss_120b": {"provider": "groq", "model": "openai/gpt-oss-120b"},
   96  }
   97  JUDGE_ORDER = tuple(JUDGES)
   98  BASELINE_SUCCESS_TYPE = "baseline_judgment"
   99  BASELINE_NONPRED_TYPES = {"baseline_failure", "baseline_run_event"}
  100  BASELINE_PROMPT_VERSION = "baseline-factuality-v1"
  101  BASELINE_SEED = 42
  102  SPEC = {
  103      "ANI": {"file": "ani.jsonl", "prompt_version": "fajc-ani-v2-development",
  104              "instr_sha": "b63625854a3d58244539689f18c72ecc0c444e6018f25499a999db2f3445462b",
  105              "expected": 411, "verifier": "ani"},
  106      "CON": {"file": "con.jsonl", "prompt_version": "fajc-con-v0-development",
  107              "instr_sha": "03136fe8aa89f55676c7758d65b313264f7326f5136c2e6ff421e75c0c1445d3",
  108              "expected": 176, "verifier": "con"},
  109  }
  110  SPEC_SUCCESS_TYPE = "fajc_outer_test_verifier_judgment"
  111  SPEC_NONPRED_TYPES = {"fajc_outer_test_verifier_failure"}
  112  SPEC_SCHEMA = "fajc-verifier-schema-v1"
  113  
  114  # Statistical settings (contract sections 14, 15, 17) + this review's pre-declared extras
  115  ALPHA = 0.05
  116  B_CONTRACT = 10_000
  117  BOOT_SEED = 42
  118  PERM_SEED = 43
  119  B_LARGE = 100_000
  120  CHUNK = 10_000  # fixed: for B a multiple of CHUNK, the first B_CONTRACT replicates of the B_LARGE run equal the B_CONTRACT run
  121  EXTRA_BOOT_SEEDS = tuple(range(1001, 1021))  # 20 pre-declared seeds
  122  EXTRA_PERM_SEEDS = tuple(range(2001, 2021))  # paired one-to-one with EXTRA_BOOT_SEEDS
  123  TIE_EPS = 1e-12  # |D*| >= |Dobs| - TIE_EPS counts as "at least as extreme"
  124  CI_PERCENTILES = (2.5, 97.5)
  125  TESTED_METRICS = ("balanced_accuracy", "cohen_kappa", "accuracy", "macro_f1")
  126  PRIMARY = "balanced_accuracy"
  127  SYSTEMS = ("vanilla", "fajc")
```

### Metrics, zero-denominator rule, bootstrap, permutation, Holm, McNemar, effective n, CI (`independent_review_v1_0.py` lines 188–385)

```python
  188  def cells(y: np.ndarray, p: np.ndarray) -> np.ndarray:
  189      """Per-row confusion cell index: 2*y + p -> 0 tn, 1 fp, 2 fn, 3 tp."""
  190      return 2 * y.astype(np.int64) + p.astype(np.int64)
  191  
  192  
  193  def counts_from_preds(y, p) -> np.ndarray:
  194      return np.bincount(cells(np.asarray(y), np.asarray(p)), minlength=4).astype(np.float64)
  195  
  196  
  197  def cluster_counts(cluster_idx: np.ndarray, y: np.ndarray, p: np.ndarray, n_clusters: int) -> np.ndarray:
  198      """(n_clusters, 4) confusion counts per cluster."""
  199      flat = cluster_idx.astype(np.int64) * 4 + cells(y, p)
  200      return np.bincount(flat, minlength=n_clusters * 4).reshape(n_clusters, 4).astype(np.float64)
  201  
  202  
  203  def _div(a, b):
  204      a = np.asarray(a, dtype=np.float64)
  205      b = np.asarray(b, dtype=np.float64)
  206      out = np.full(np.broadcast(a, b).shape, np.nan)
  207      np.divide(a, b, out=out, where=(b != 0))
  208      return out
  209  
  210  
  211  def metrics_from_counts(c: np.ndarray) -> dict:
  212      c = np.asarray(c, dtype=np.float64)
  213      tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
  214      n = tn + fp + fn + tp
  215      acc = _div(tp + tn, n)
  216      rec1 = _div(tp, tp + fn)
  217      rec0 = _div(tn, tn + fp)
  218      prec1 = _div(tp, tp + fp)
  219      prec0 = _div(tn, tn + fn)
  220      f1_1 = _div(2 * tp, 2 * tp + fp + fn)
  221      f1_0 = _div(2 * tn, 2 * tn + fn + fp)
  222      pe = _div((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp), n * n)
  223      kappa = _div(acc - pe, 1.0 - pe)
  224      ba = (rec0 + rec1) / 2.0
  225      return {
  226          "accuracy": acc, "balanced_accuracy": ba, "cohen_kappa": kappa,
  227          "macro_precision": (prec0 + prec1) / 2.0, "macro_recall": ba, "macro_f1": (f1_0 + f1_1) / 2.0,
  228          "precision_not_supported": prec0, "recall_not_supported": rec0, "f1_not_supported": f1_0,
  229          "precision_supported": prec1, "recall_supported": rec1, "f1_supported": f1_1,
  230      }
  231  
  232  
  233  def metric_block(c: np.ndarray) -> dict:
  234      m = {k: float(v) for k, v in metrics_from_counts(c).items()}
  235      tn, fp, fn, tp = (int(round(x)) for x in c)
  236      m["n"] = tn + fp + fn + tp
  237      m["support_not_supported"] = tn + fp
  238      m["support_supported"] = fn + tp
  239      m["confusion_matrix"] = {"rows_gold_cols_pred_order": list(LABELS), "matrix": [[tn, fp], [fn, tp]]}
  240      return m
  241  
  242  
  243  # --------------------------------------------------------------------------------------
  244  # Resampling engines (all vectorised over replicates, processed in fixed chunks)
  245  # --------------------------------------------------------------------------------------
  246  def stratified_multiplicities(rng: np.random.Generator, strata: list, n_clusters: int, nrep: int) -> np.ndarray:
  247      """(nrep, n_clusters) multiplicities; within each stratum m_k clusters drawn with replacement
  248      from that stratum's m_k clusters. Draw order: strata in list order."""
  249      W = np.zeros(nrep * n_clusters, dtype=np.float64)
  250      base = (np.arange(nrep, dtype=np.int64) * n_clusters)[:, None]
  251      for idx in strata:
  252          m = len(idx)
  253          draws = rng.integers(0, m, size=(nrep, m))
  254          flat = (base + idx[draws]).ravel()
  255          W += np.bincount(flat, minlength=nrep * n_clusters)
  256      return W.reshape(nrep, n_clusters)
  257  
  258  
  259  def bootstrap_counts(C: np.ndarray, strata: list, B: int, seed: int, chunk: int = CHUNK):
  260      """C: (K, S, 4) per-cluster counts for S series. Returns (B, S, 4) replicate counts.
  261      The same multiplicity vector is applied to every series (pairing + cross-judge jointness)."""
  262      K, S, _ = C.shape
  263      Cf = C.reshape(K, S * 4)
  264      rng = np.random.default_rng(seed)
  265      out = np.empty((B, S, 4), dtype=np.float64)
  266      done = 0
  267      while done < B:
  268          nrep = min(chunk, B - done)
  269          W = stratified_multiplicities(rng, strata, K, nrep)
  270          out[done:done + nrep] = (W @ Cf).reshape(nrep, S, 4)
  271          done += nrep
  272      return out
  273  
  274  
  275  def permutation_counts(Cv: np.ndarray, Cf: np.ndarray, B: int, seed: int, chunk: int = CHUNK):
  276      """Cv, Cf: (K, J, 4). Each cluster swapped with prob 1/2, independently; the same swap
  277      vector is used for all J series in a replicate. Yields (A*, F*) each (nrep, J, 4):
  278      A* = Cv + s*(Cf-Cv) (the 'vanilla-labelled' system), F* = Cf - s*(Cf-Cv)."""
  279      K, J, _ = Cv.shape
  280      D = (Cf - Cv).reshape(K, J * 4)
  281      Vtot = Cv.sum(axis=0)  # (J,4)
  282      Ftot = Cf.sum(axis=0)
  283      rng = np.random.default_rng(seed)
  284      done = 0
  285      while done < B:
  286          nrep = min(chunk, B - done)
  287          s = rng.integers(0, 2, size=(nrep, K)).astype(np.float64)
  288          shift = (s @ D).reshape(nrep, J, 4)
  289          yield Vtot[None] + shift, Ftot[None] - shift
  290          done += nrep
  291  
  292  
  293  def perm_pvalue(null_abs_count_ge: int, B: int) -> float:
  294      return (1.0 + null_abs_count_ge) / (1.0 + B)
  295  
  296  
  297  def permutation_test(Cv, Cf, metrics, B, seed, chunk=CHUNK):
  298      """Returns per metric: observed deltas (J,), p-values (J,), exceed counts (J,), nonfinite (J,)."""
  299      obs = {m: metrics_from_counts(Cf.sum(0))[m] - metrics_from_counts(Cv.sum(0))[m] for m in metrics}
  300      ge = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
  301      nonfinite = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
  302      near_tie = {m: np.zeros(Cv.shape[1], dtype=np.int64) for m in metrics}
  303      for A, F in permutation_counts(Cv, Cf, B, seed, chunk):
  304          mA, mF = metrics_from_counts(A), metrics_from_counts(F)
  305          for m in metrics:
  306              d = mF[m] - mA[m]  # (nrep, J)
  307              fin = np.isfinite(d)
  308              nonfinite[m] += (~fin).sum(axis=0)
  309              ad = np.abs(d)
  310              thr = np.abs(obs[m])[None]
  311              ge[m] += (fin & (ad >= thr - TIE_EPS)).sum(axis=0)
  312              near_tie[m] += (fin & (np.abs(ad - thr) <= TIE_EPS)).sum(axis=0)
  313      return {m: {"observed_delta": obs[m], "p_value": np.array([perm_pvalue(g, B) for g in ge[m]]),
  314                  "count_abs_ge": ge[m], "nonfinite_replicates": nonfinite[m],
  315                  "replicates_within_tie_eps": near_tie[m], "B": B, "seed": seed} for m in metrics}
  316  
  317  
  318  def holm(pvals) -> tuple[np.ndarray, np.ndarray]:
  319      """Holm step-down adjusted p-values and reject decisions at ALPHA (original order)."""
  320      p = np.asarray(pvals, dtype=np.float64)
  321      m = len(p)
  322      order = np.argsort(p, kind="mergesort")
  323      adj_sorted = np.empty(m)
  324      running = 0.0
  325      for i, j in enumerate(order):
  326          running = max(running, min(1.0, (m - i) * p[j]))
  327          adj_sorted[i] = running
  328      adj = np.empty(m)
  329      adj[order] = adj_sorted
  330      return adj, adj <= ALPHA
  331  
  332  
  333  def clustered_mcnemar(cluster_idx, y, pv, pf, n_clusters) -> dict:
  334      """Durkalski et al. (2003): X2 = (sum b_k - sum c_k)^2 / sum (b_k - c_k)^2, df = 1.
  335      b_k: vanilla correct & FAJC wrong; c_k: vanilla wrong & FAJC correct."""
  336      cv = pv == y
  337      cf = pf == y
  338      b = np.bincount(cluster_idx, weights=(cv & ~cf).astype(float), minlength=n_clusters)
  339      c = np.bincount(cluster_idx, weights=(~cv & cf).astype(float), minlength=n_clusters)
  340      num = (b.sum() - c.sum()) ** 2
  341      den = float(((b - c) ** 2).sum())
  342      x2 = num / den if den > 0 else float("nan")
  343      p = float(stats.chi2.sf(x2, 1)) if den > 0 else float("nan")
  344      return {"b_total": int(b.sum()), "c_total": int(c.sum()), "clusters_with_discordance": int(((b + c) > 0).sum()),
  345              "statistic": float(x2), "df": 1, "p_value": p, "n_clusters": int(n_clusters)}
  346  
  347  
  348  def exact_mcnemar(y, pv, pf) -> dict:
  349      cv = pv == y
  350      cf = pf == y
  351      b = int((cv & ~cf).sum())
  352      c = int((~cv & cf).sum())
  353      n = b + c
  354      p = 1.0 if n == 0 else float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))
  355      return {"b": b, "c": c, "n_discordant": n, "p_value": p,
  356              "note": "diagnostic only; assumes independent sentences, violated by query clustering"}
  357  
  358  
  359  def effective_n(cluster_idx, d, n_clusters) -> dict:
  360      """Design effect of the mean paired correctness difference d_i (cluster-robust vs iid)."""
  361      n = len(d)
  362      dbar = d.mean()
  363      s2 = d.var(ddof=1)
  364      v_iid = s2 / n if n > 1 else float("nan")
  365      r = np.bincount(cluster_idx, weights=d - dbar, minlength=n_clusters)
  366      v_cl = n_clusters / (n_clusters - 1) * float((r ** 2).sum()) / n ** 2
  367      deff = v_cl / v_iid if v_iid > 0 else float("nan")
  368      sizes = np.bincount(cluster_idx, minlength=n_clusters)
  369      return {"n_rows": n, "n_clusters": int(n_clusters), "mean_cluster_size": float(sizes.mean()),
  370              "max_cluster_size": int(sizes.max()), "kish_size_n_eff": float(sizes.sum() ** 2 / (sizes ** 2).sum()),
  371              "deff_paired_accuracy_difference": float(deff),
  372              "n_eff_paired_accuracy_difference": float(n / deff) if deff and np.isfinite(deff) and deff > 0 else float("nan")}
  373  
  374  
  375  def percentile_ci(x: np.ndarray) -> tuple[float, float, int]:
  376      x = np.asarray(x, dtype=np.float64)
  377      fin = np.isfinite(x)
  378      nf = int((~fin).sum())
  379      if fin.sum() == 0:
  380          return float("nan"), float("nan"), nf
  381      lo, hi = np.percentile(x[fin], CI_PERCENTILES)  # numpy default 'linear'
  382      return float(lo), float(hi), nf
  383  
  384  
  385  # --------------------------------------------------------------------------------------
```

### Data loading: hashes, audits, canonical with gold check (lines 466–475) (`independent_review_v1_0.py` lines 423–480)

```python
  423  def build_identity(ck: Checks) -> tuple[pd.DataFrame, dict]:
  424      """Validate every input and return the identity table (long: judge x 1352) + structural facts.
  425      Raises RuntimeError at the end if any check failed (fail closed)."""
  426      facts = {}
  427      # ---------- hashes and audit statuses ----------
  428      for name, path, exp in [("canonical", CANONICAL, CANONICAL_SHA256), ("assignments", ASSIGN, ASSIGN_SHA256),
  429                              ("routing", ROUTING, ROUTING_SHA256)]:
  430          h = sha256_file(path)
  431          ck.add(f"sha256_{name}_matches_contract", h == exp, h)
  432      for name, path, exp in [("contract_json", CONTRACT_JSON, CONTRACT_JSON_SHA256), ("contract_md", CONTRACT_MD, CONTRACT_MD_SHA256)]:
  433          h = sha256_file(path)
  434          ck.add(f"sha256_{name}_matches_erratum", h == exp, h)
  435      contract = json.loads(CONTRACT_JSON.read_text(encoding="utf-8"))
  436      ck.add("contract_status_frozen", contract.get("status") == "FROZEN")
  437      ck.add("contract_rule_is_REPLACE_V1", contract["9_final_fajc_prediction"]["rule_id"] == "REPLACE_V1")
  438      ck.add("contract_ci_settings_match_locked", contract["14_confidence_intervals"]["replicates"] == B_CONTRACT
  439             and contract["14_confidence_intervals"]["seed"] == BOOT_SEED and contract["14_confidence_intervals"]["alpha"] == ALPHA)
  440      ck.add("contract_perm_settings_match_locked", contract["15_paired_tests"]["permutations"] == B_CONTRACT
  441             and contract["15_paired_tests"]["seed"] == PERM_SEED)
  442      ck.add("contract_expected_counts_match_locked",
  443             contract["1_dataset_and_gold"]["expected_gold_counts"] == EXPECTED_GOLD_COUNTS
  444             and contract["8_routing_source"]["expected_route_counts"] == EXPECTED_ROUTES
  445             and {int(k): v for k, v in contract["4_folds"]["expected_rows_per_fold"].items()} == EXPECTED_ROWS_PER_FOLD
  446             and {int(k): v for k, v in contract["8_routing_source"]["frozen_thresholds"].items()} == FROZEN_THRESHOLDS)
  447      rm = json.loads(ROUTING_MANIFEST.read_text(encoding="utf-8"))
  448      ck.add("routing_manifest_status", rm.get("status") == ROUTING_MANIFEST_STATUS, rm.get("status"))
  449      ra = json.loads(ROUTING_AUDIT.read_text(encoding="utf-8"))
  450      ck.add("routing_audit_pass_0_problems", ra.get("status") == "PASS" and len(ra.get("problems", [None])) == 0)
  451      na = json.loads(NLI_AUDIT.read_text(encoding="utf-8"))
  452      ck.add("nli_feature_audit_pass_0_failed_0_problems", na.get("status") == "PASS" and na.get("checks_failed") == 0
  453             and len(na.get("problems", [None])) == 0)
  454      for route, path in [("ANI", ANI_AUDIT), ("CON", CON_AUDIT)]:
  455          a = json.loads(path.read_text(encoding="utf-8"))
  456          ck.add(f"{route}_verifier_audit_pass_0_failed_0_problems", a.get("status") == "PASS" and a.get("checks_failed") == 0
  457                 and len(a.get("problems", [None])) == 0)
  458          ck.add(f"{route}_audit_instruction_sha_matches_contract", a.get("prompt_instruction_sha256") == SPEC[route]["instr_sha"])
  459  
  460      # ---------- canonical ----------
  461      can = pd.read_parquet(CANONICAL, columns=["language", "query_id", "sentence_id", GOLD_COL, FINE_COL])
  462      ck.add("canonical_rows_1352", len(can) == N_SENT, len(can))
  463      ck.add("canonical_query_id_is_string", all(isinstance(x, str) for x in can["query_id"]))
  464      ck.add("canonical_sentence_id_integer_dtype", pd.api.types.is_integer_dtype(can["sentence_id"]), str(can["sentence_id"].dtype))
  465      lang_raw = can["language"].astype(str)
  466      ck.add("canonical_language_already_normalised", bool((lang_raw == lang_raw.map(_norm_lang)).all()))
  467      can = can.assign(language=lang_raw.map(_norm_lang), query_id=can["query_id"].astype(object),
  468                       sentence_id=can["sentence_id"].astype(np.int64))
  469      keys = list(zip(can.language, can.query_id, can.sentence_id))
  470      ck.add("canonical_sentence_key_unique", len(set(keys)) == N_SENT)
  471      gold_vals = Counter(can[GOLD_COL].tolist())
  472      ck.add("gold_value_set_and_counts_match_contract", dict(gold_vals) == EXPECTED_GOLD_COUNTS, dict(gold_vals))
  473      ck.add("fine_grained_no_missing", bool(can[FINE_COL].notna().all()))
  474      facts["gold_counts"] = dict(gold_vals)
  475  
  476      # ---------- assignments ----------
  477      asg = pd.read_parquet(ASSIGN)
  478      ck.add("assignments_rows_750", len(asg) == N_QUERIES, len(asg))
  479      asg = asg.assign(language=asg["language"].astype(str).map(_norm_lang), query_id=asg["query_id"].astype(object))
  480      ck.add("assignments_query_unique", not asg.duplicated(["language", "query_id"]).any())
```

### Identity table, REPLACE_V1, identity hash (`independent_review_v1_0.py` lines 666–700)

```python
  666                      GOLD_COL, FINE_COL]].reset_index(drop=True)
  667      for j in JUDGES:
  668          t = base_cols.copy()
  669          t.insert(0, "judge_id", j)
  670          ks = list(zip(t.language, t.query_id, t.sentence_id))
  671          t["vanilla_verdict"] = [base_pred[j].get(kk) for kk in ks]
  672          t["specialist_verdict"] = [spec_pred[j].get(kk) if route_of[kk] != "NONE" else None for kk in ks]
  673          # REPLACE_V1
  674          t["fajc_verdict"] = np.where(t["route"] == "NONE", t["vanilla_verdict"], t["specialist_verdict"])
  675          rows.append(t)
  676      idt = pd.concat(rows, ignore_index=True)
  677      ck.add("identity_rows_3x1352", len(idt) == 3 * N_SENT, len(idt))
  678      ck.add("identity_key_unique", not idt.duplicated(["judge_id", "outer_fold", "language", "query_id", "sentence_id"]).any())
  679      ck.add("identity_no_missing_vanilla", bool(idt["vanilla_verdict"].notna().all()))
  680      ck.add("identity_routed_rows_have_specialist", bool(idt.loc[idt.route != "NONE", "specialist_verdict"].notna().all()))
  681      ck.add("identity_none_rows_have_no_specialist", bool(idt.loc[idt.route == "NONE", "specialist_verdict"].isna().all()))
  682      ck.add("identity_final_values_allowed", set(idt["fajc_verdict"]) <= set(LABEL_TO_INT))
  683      ck.add("identity_none_final_equals_vanilla", bool((idt.loc[idt.route == "NONE", "fajc_verdict"] == idt.loc[idt.route == "NONE", "vanilla_verdict"]).all()))
  684      ck.add("identity_routed_final_equals_specialist", bool((idt.loc[idt.route != "NONE", "fajc_verdict"] == idt.loc[idt.route != "NONE", "specialist_verdict"]).all()))
  685      ck.add("identity_specialist_rows_per_judge_587",
  686             all((g.route != "NONE").sum() == EXPECTED_ROUTES["ANI"] + EXPECTED_ROUTES["CON"] for _, g in idt.groupby("judge_id")))
  687      idt = idt.sort_values(["judge_id", "outer_fold", "language", "query_id", "sentence_id"], kind="mergesort").reset_index(drop=True)
  688      facts["identity_table_sha256"] = identity_hash(idt)
  689      facts["identity_columns"] = list(idt.columns)
  690      return idt, facts
  691  
  692  
  693  def identity_hash(idt: pd.DataFrame) -> str:
  694      buf = io.StringIO()
  695      idt.to_csv(buf, index=False, lineterminator="\n", na_rep="<NA>")
  696      return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
  697  
  698  
  699  # --------------------------------------------------------------------------------------
  700  # Analysis on an identity table (real or synthetic). Pure function of the table.
```

### Array preparation, bootstrap and permutation summaries (`independent_review_v1_0.py` lines 702–788)

```python
  702  def prepare_arrays(idt: pd.DataFrame, judges) -> dict:
  703      """Arrays aligned on the common 1352-row order (sorted fold, language, query_id, sentence_id)."""
  704      ref = idt[idt.judge_id == judges[0]].sort_values(["outer_fold", "language", "query_id", "sentence_id"], kind="mergesort")
  705      keycols = ["outer_fold", "language", "query_id", "sentence_id"]
  706      keyref = ref[keycols].reset_index(drop=True)
  707      y = ref[GOLD_COL].map(LABEL_TO_INT).to_numpy(np.int64)
  708      fold = ref["outer_fold"].to_numpy(np.int64)
  709      qkeys = pd.Index(sorted(set(zip(ref.outer_fold, ref.query_key))))
  710      q_idx = qkeys.get_indexer(list(zip(ref.outer_fold, ref.query_key)))
  711      ckeys = pd.Index(sorted(set(zip(ref.outer_fold, ref.context_group_id.astype(str)))))
  712      c_idx = ckeys.get_indexer(list(zip(ref.outer_fold, ref.context_group_id.astype(str))))
  713      if (q_idx < 0).any() or (c_idx < 0).any():
  714          raise RuntimeError("cluster index failure")
  715      pv, pf = {}, {}
  716      for j in judges:
  717          t = idt[idt.judge_id == j].sort_values(keycols, kind="mergesort").reset_index(drop=True)
  718          if not t[keycols].equals(keyref) or not (t[GOLD_COL].map(LABEL_TO_INT).to_numpy() == y).all():
  719              raise RuntimeError(f"row alignment failure for judge {j}")
  720          pv[j] = t["vanilla_verdict"].map(LABEL_TO_INT).to_numpy(np.int64)
  721          pf[j] = t["fajc_verdict"].map(LABEL_TO_INT).to_numpy(np.int64)
  722      return {"judges": list(judges), "y": y, "fold": fold, "q_idx": q_idx, "q_fold": np.array([f for f, _ in qkeys]),
  723              "c_idx": c_idx, "c_fold": np.array([f for f, _ in ckeys]), "nq": len(qkeys), "nc": len(ckeys),
  724              "pv": pv, "pf": pf, "route": ref["route"].to_numpy(), "language": ref["language"].to_numpy(),
  725              "fine": ref[FINE_COL].to_numpy()}
  726  
  727  
  728  def strata_from(cluster_fold: np.ndarray) -> list:
  729      return [np.flatnonzero(cluster_fold == f) for f in sorted(set(cluster_fold.tolist()))]
  730  
  731  
  732  def stacked_cluster_counts(A, idx_key, nclu_key):
  733      """(K, 2J, 4): series order [j0 vanilla, j0 fajc, j1 vanilla, ...]."""
  734      out = []
  735      for j in A["judges"]:
  736          out.append(cluster_counts(A[idx_key], A["y"], A["pv"][j], A[nclu_key]))
  737          out.append(cluster_counts(A[idx_key], A["y"], A["pf"][j], A[nclu_key]))
  738      return np.stack(out, axis=1)
  739  
  740  
  741  def bootstrap_summary(A, cluster: str, B: int, seed: int, metrics=METRIC_NAMES) -> dict:
  742      idx_key, n_key, fold_key = ("q_idx", "nq", "q_fold") if cluster == "query" else ("c_idx", "nc", "c_fold")
  743      C = stacked_cluster_counts(A, idx_key, n_key)
  744      reps = bootstrap_counts(C, strata_from(A[fold_key]), B, seed)
  745      J = len(A["judges"])
  746      M = metrics_from_counts(reps)  # each (B, 2J)
  747      res = {"B": B, "seed": seed, "cluster_unit": cluster, "stratified_by_fold": True, "per_judge": {}}
  748      deltas_ba = []
  749      for ji, j in enumerate(A["judges"]):
  750          rj = {}
  751          for m in metrics:
  752              v, f = M[m][:, 2 * ji], M[m][:, 2 * ji + 1]
  753              d = f - v
  754              lo_v, hi_v, nf_v = percentile_ci(v)
  755              lo_f, hi_f, nf_f = percentile_ci(f)
  756              lo_d, hi_d, nf_d = percentile_ci(d)
  757              rj[m] = {"vanilla_ci": [lo_v, hi_v], "fajc_ci": [lo_f, hi_f], "delta_ci": [lo_d, hi_d],
  758                       "nonfinite": {"vanilla": nf_v, "fajc": nf_f, "delta": nf_d}}
  759              if m == PRIMARY:
  760                  deltas_ba.append(d)
  761          res["per_judge"][j] = rj
  762      mean_d = np.mean(np.stack(deltas_ba, axis=1), axis=1)
  763      lo, hi, nf = percentile_ci(mean_d)
  764      res["cross_judge_mean_delta_ba"] = {"ci": [lo, hi], "nonfinite": nf,
  765                                          "label": "DESCRIPTIVE ONLY: joint cluster bootstrap, same resampled clusters for all judges"}
  766      return res
  767  
  768  
  769  def permutation_summary(A, cluster: str, B: int, seed: int, metrics=TESTED_METRICS) -> dict:
  770      idx_key, n_key = ("q_idx", "nq") if cluster == "query" else ("c_idx", "nc")
  771      Cv = np.stack([cluster_counts(A[idx_key], A["y"], A["pv"][j], A[n_key]) for j in A["judges"]], axis=1)
  772      Cf = np.stack([cluster_counts(A[idx_key], A["y"], A["pf"][j], A[n_key]) for j in A["judges"]], axis=1)
  773      pt = permutation_test(Cv, Cf, metrics, B, seed)
  774      res = {"B": B, "seed": seed, "cluster_unit": cluster, "per_metric": {}}
  775      for m in metrics:
  776          r = pt[m]
  777          entry = {"per_judge": {}}
  778          adj, rej = holm(r["p_value"])
  779          for ji, j in enumerate(A["judges"]):
  780              entry["per_judge"][j] = {"observed_delta": float(r["observed_delta"][ji]), "p_value": float(r["p_value"][ji]),
  781                                       "count_abs_ge": int(r["count_abs_ge"][ji]),
  782                                       "nonfinite_replicates": int(r["nonfinite_replicates"][ji]),
  783                                       "replicates_within_tie_eps": int(r["replicates_within_tie_eps"][ji]),
  784                                       "holm_adjusted_p": float(adj[ji]), "holm_reject_at_0.05": bool(rej[ji])}
  785          res["per_metric"][m] = entry
  786      return res
  787  
  788  
```

### Stability study (`independent_review_v1_0.py` lines 846–912)

```python
  846  def stability_quantities(r: dict, judges) -> dict:
  847      """Flatten the stochastic outputs of one analysis run into {name: value}."""
  848      q = {}
  849      for m, e in r["permutation_query"]["per_metric"].items():
  850          for j in judges:
  851              q[f"p_perm_query/{m}/{j}"] = e["per_judge"][j]["p_value"]
  852              q[f"holm_adj_query/{m}/{j}"] = e["per_judge"][j]["holm_adjusted_p"]
  853      for j in judges:
  854          q[f"p_perm_context/{PRIMARY}/{j}"] = r["permutation_context_group"]["per_metric"][PRIMARY]["per_judge"][j]["p_value"]
  855      for key, name in (("bootstrap_query", "query"), ("bootstrap_context_group", "context")):
  856          for j in judges:
  857              for m, e in r[key]["per_judge"][j].items():
  858                  if name == "context" and m != PRIMARY:
  859                      continue
  860                  for s in ("vanilla_ci", "fajc_ci", "delta_ci"):
  861                      q[f"ci_{name}/{m}/{j}/{s}/lo"] = e[s][0]
  862                      q[f"ci_{name}/{m}/{j}/{s}/hi"] = e[s][1]
  863          q[f"ci_{name}/cross_judge_mean_delta_ba/lo"] = r[key]["cross_judge_mean_delta_ba"]["ci"][0]
  864          q[f"ci_{name}/cross_judge_mean_delta_ba/hi"] = r[key]["cross_judge_mean_delta_ba"]["ci"][1]
  865      return q
  866  
  867  
  868  def holm_decisions(r: dict, judges) -> dict:
  869      return {f"{m}/{j}": r["permutation_query"]["per_metric"][m]["per_judge"][j]["holm_reject_at_0.05"]
  870              for m in TESTED_METRICS for j in judges}
  871  
  872  
  873  def stability_study(A, contract_run: dict, large_run: dict | None, extra_runs: list) -> dict:
  874      judges = A["judges"]
  875      base_q = stability_quantities(contract_run, judges)
  876      base_h = holm_decisions(contract_run, judges)
  877      vals = {k: [] for k in base_q}
  878      for r in extra_runs:
  879          q = stability_quantities(r, judges)
  880          for k in vals:
  881              vals[k].append(q[k])
  882      summary = {}
  883      for k, v in vals.items():
  884          v = np.asarray(v, dtype=float)
  885          entry = {"contract_seed_value": base_q[k], "extra_seed_values": v.tolist(),
  886                   "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "mean": float(np.nanmean(v)),
  887                   "sd_across_seeds": float(np.nanstd(v, ddof=1))}
  888          if k.startswith("p_perm"):
  889              p = base_q[k]
  890              entry["binomial_mc_se_at_B_contract"] = float(math.sqrt(max(p, 1 / (B_CONTRACT + 1)) * (1 - p) / B_CONTRACT))
  891          if large_run is not None:
  892              entry["B_large_value"] = stability_quantities(large_run, judges)[k]
  893          summary[k] = entry
  894      decision_changes = []
  895      for i, r in enumerate(extra_runs):
  896          h = holm_decisions(r, judges)
  897          for k in base_h:
  898              if h[k] != base_h[k]:
  899                  decision_changes.append({"seed_index": i, "boot_seed": EXTRA_BOOT_SEEDS[i], "perm_seed": EXTRA_PERM_SEEDS[i],
  900                                           "family_judge": k, "contract_decision": base_h[k], "this_seed_decision": h[k]})
  901      large_changes = []
  902      if large_run is not None:
  903          h = holm_decisions(large_run, judges)
  904          large_changes = [{"family_judge": k, "contract_decision": base_h[k], "B_large_decision": h[k]} for k in base_h if h[k] != base_h[k]]
  905      return {"extra_boot_seeds": list(EXTRA_BOOT_SEEDS), "extra_perm_seeds": list(EXTRA_PERM_SEEDS), "B_extra": B_CONTRACT,
  906              "quantities": summary, "holm_decision_changes_extra_seeds": decision_changes,
  907              "holm_decision_changes_B_large": large_changes,
  908              "any_holm_decision_change": bool(decision_changes or large_changes),
  909              "note": "No seed or result is selected by significance; all pre-declared seeds are reported."}
  910  
  911  
  912  # --------------------------------------------------------------------------------------
```

### Comparison tolerances (`independent_review_v1_0.py` lines 1256–1323)

```python
 1256  def _decimals(v) -> int | None:
 1257      if isinstance(v, bool) or not isinstance(v, float):
 1258          return None
 1259      s = repr(v)
 1260      if "e" in s or "E" in s:
 1261          return None
 1262      d = len(s.split(".")[1]) if "." in s else 0
 1263      return d if d < 15 else None
 1264  
 1265  
 1266  def point_tol(ref_value) -> float:
 1267      d = _decimals(ref_value)
 1268      return 1e-12 if d is None else 0.5 * 10 ** (-d) + 1e-12
 1269  
 1270  
 1271  def find_candidates(flat, required: list[set], forbid: set = frozenset(), last_in: set | None = None):
 1272      out = []
 1273      for path, val in flat:
 1274          if isinstance(val, bool) or not isinstance(val, (int, float)):
 1275              continue
 1276          tk = _toks(path)
 1277          if forbid and any(any(f == t or (len(f) > 3 and f in t) for f in forbid) for t in tk):
 1278              continue
 1279          if last_in is not None and tk[-1] not in last_in:
 1280              continue
 1281          if all(any(t in grp for t in tk) for grp in required):
 1282              out.append((path, val))
 1283      return out
 1284  
 1285  
 1286  def compare_item(mine: float, cands: list, kind: str, tol: dict) -> dict:
 1287      if not cands:
 1288          return {"status": "NOT_FOUND", "mine": mine}
 1289      vals = {float(v) for _, v in cands}
 1290      if len(vals) > 1:
 1291          return {"status": "INCONCLUSIVE", "reason": "ambiguous_match", "mine": mine, "candidates": [list(p) for p, _ in cands][:10]}
 1292      path, ref = cands[0]
 1293      ref = float(ref)
 1294      item = {"mine": mine, "reference": ref, "reference_path": list(path), "abs_diff": abs(mine - ref) if np.isfinite(mine) else None}
 1295      if not (np.isfinite(mine) and np.isfinite(ref)):
 1296          item["status"] = "PASS" if (np.isnan(mine) and np.isnan(ref)) else "FAIL"
 1297          return item
 1298      if kind == "count":
 1299          item["status"] = "PASS" if mine == ref else "FAIL"
 1300      elif kind == "point":
 1301          tl = point_tol(cands[0][1])
 1302          item["tolerance"] = tl
 1303          item["status"] = "PASS" if abs(mine - ref) <= tl else "FAIL"
 1304      elif kind in ("ci", "pvalue"):
 1305          p_tol, f_tol = tol["pass"], tol["fail"]
 1306          item["tolerance_pass"], item["tolerance_fail"] = p_tol, f_tol
 1307          d = abs(mine - ref)
 1308          item["status"] = "PASS" if d <= p_tol else ("FAIL" if d > f_tol else "INCONCLUSIVE")
 1309      return item
 1310  
 1311  
 1312  def mc_tol_ci(sd_seed: float) -> dict:
 1313      return {"pass": max(4 * math.sqrt(2) * sd_seed, 1e-9), "fail": max(8 * math.sqrt(2) * sd_seed, 1e-9)}
 1314  
 1315  
 1316  def mc_tol_p(p_mine: float, B_mine: int, B_ref: int) -> dict:
 1317      def se(p, B):
 1318          p = min(max(p, 1 / (B + 1)), 1 - 1 / (B + 1))
 1319          return math.sqrt(p * (1 - p) / B)
 1320      s = math.sqrt(se(p_mine, B_mine) ** 2 + se(p_mine, B_ref) ** 2)
 1321      return {"pass": max(4 * s, 1e-12), "fail": max(8 * s, 1e-12)}
 1322  
 1323  
```

### Freeze guard and freeze manifest writer (`independent_review_v1_0.py` lines 1494–1530)

```python
 1494  def freeze_ok(path: Path = FREEZE_PATH) -> tuple[bool, str]:
 1495      if not path.exists():
 1496          return False, f"freeze manifest missing: {path}"
 1497      man = json.loads(path.read_text(encoding="utf-8"))
 1498      if man.get("script_sha256") != sha256_file(SCRIPT_PATH):
 1499          return False, "script hash does not match freeze manifest"
 1500      if not PROTOCOL_PATH.exists() or man.get("protocol_sha256") != sha256_file(PROTOCOL_PATH):
 1501          return False, "protocol hash does not match freeze manifest"
 1502      return True, "ok"
 1503  
 1504  
 1505  def do_freeze() -> dict:
 1506      for p in (PROTOCOL_PATH, OUT_DIR / "selftest_report.json", PREFLIGHT_PATH):
 1507          if not p.exists():
 1508              raise SystemExit(f"cannot freeze: {p.name} missing")
 1509      st = json.loads((OUT_DIR / "selftest_report.json").read_text(encoding="utf-8"))
 1510      pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
 1511      if st.get("status") != "PASS" or pf.get("status") != "PASS":
 1512          raise SystemExit("cannot freeze: selftest or preflight not PASS")
 1513      man = {
 1514          "review_id": "INDEPENDENT_STATISTICAL_REVIEW_V1_0",
 1515          "frozen_utc": utc_now(),
 1516          "script": SCRIPT_PATH.name, "script_sha256": sha256_file(SCRIPT_PATH),
 1517          "protocol": PROTOCOL_PATH.name, "protocol_sha256": sha256_file(PROTOCOL_PATH),
 1518          "selftest_report_sha256": sha256_file(OUT_DIR / "selftest_report.json"),
 1519          "preflight_report_sha256": sha256_file(PREFLIGHT_PATH),
 1520          "identity_table_sha256_from_preflight": pf["structural_facts"]["identity_table_sha256"],
 1521          "contract_json_sha256": sha256_file(CONTRACT_JSON), "contract_md_sha256": sha256_file(CONTRACT_MD),
 1522          "contract_erratum_sha256": sha256_file(CONTRACT_ERRATUM),
 1523          "environment": env_versions(),
 1524          "statements": {
 1525              "no_metric_computed_on_real_data": True,
 1526              "no_prediction_vs_gold_comparison_on_real_data": True,
 1527              "no_existing_evaluation_result_read": True,
 1528              "existing_evaluator_script_not_opened": True,
 1529              "files_read_from_evaluation_directory": ["evaluation_contract.json", "evaluation_contract.md", "contract_erratum.md"],
 1530          },
```

### CLI dispatch: preflight, freeze, approval guard, run entry (`independent_review_v1_0.py` lines 1556–1612)

```python
 1556          rep["environment"] = env_versions()
 1557          write_json(OUT_DIR / "selftest_report.json", rep)
 1558          print(json.dumps({"status": rep["status"], "n_tests": rep["n_tests"], "n_failed": rep["n_failed"], "timing": rep.get("timing")}, indent=2))
 1559          return 0 if rep["status"] == "PASS" else 1
 1560  
 1561      if a.preflight:
 1562          ck = Checks()
 1563          t0 = time.perf_counter()
 1564          try:
 1565              _, facts = build_identity(ck)
 1566          except Exception as e:  # report and fail closed
 1567              ck.add("preflight_completed_without_exception", False, f"{type(e).__name__}: {e}")
 1568              facts = {}
 1569          rep = {"mode": "preflight", "created_utc": utc_now(), "script_sha256": sha256_file(SCRIPT_PATH),
 1570                 "metrics_computed": False, "prediction_vs_gold_comparisons": False,
 1571                 "n_checks": len(ck.items), "n_failed": len(ck.failed), "status": "PASS" if not ck.failed else "FAIL",
 1572                 "checks": ck.items, "structural_facts": facts, "seconds": round(time.perf_counter() - t0, 2),
 1573                 "environment": env_versions()}
 1574          write_json(PREFLIGHT_PATH, rep)
 1575          print(json.dumps({"status": rep["status"], "n_checks": rep["n_checks"], "n_failed": rep["n_failed"],
 1576                            "failed": ck.failed}, indent=2))
 1577          return 0 if rep["status"] == "PASS" else 1
 1578  
 1579      if a.freeze:
 1580          man = do_freeze()
 1581          print(json.dumps(man, indent=2))
 1582          return 0
 1583  
 1584      ok, why = freeze_ok()
 1585      if not ok:
 1586          raise SystemExit(f"REFUSED: {why}")
 1587  
 1588      if not a.approved_by_user:
 1589          raise SystemExit("REFUSED: --run/--compare/--compare-schema require --approved-by-user (user review of the frozen protocol)")
 1590  
 1591      if a.compare_schema:
 1592          out = {}
 1593          for name in REFERENCE_OUTPUTS:
 1594              p = EVAL_DIR / name
 1595              out[name] = [list(pp) for pp, _ in flatten(json.loads(p.read_text(encoding="utf-8")))] if p.exists() else None
 1596          write_json(OUT_DIR / "reference_schema_paths_values_redacted.json", out)
 1597          print("wrote key paths only (values redacted)")
 1598          return 0
 1599  
 1600      if a.run:
 1601          pf = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
 1602          ck = Checks()
 1603          idt, facts = build_identity(ck)
 1604          if ck.failed:
 1605              raise SystemExit(f"REFUSED: integrity checks failed: {ck.failed}")
 1606          if facts["identity_table_sha256"] != pf["structural_facts"]["identity_table_sha256"]:
 1607              raise SystemExit("REFUSED: identity table differs from the frozen preflight")
 1608          A = prepare_arrays(idt, list(JUDGE_ORDER))
 1609          started = utc_now()
 1610          res = {"mode": "run", "started_utc": started, "script_sha256": sha256_file(SCRIPT_PATH),
 1611                 "freeze_manifest_sha256": sha256_file(FREEZE_PATH), "identity_table_sha256": facts["identity_table_sha256"],
 1612                 "environment": env_versions()}
```

## 3. Synthetic self-test report (selftest_report.json, verbatim)

```json
{
 "mode": "selftest",
 "created_utc": "2026-11-20T13:08:17Z",
 "uses_real_data": false,
 "tests": [
  {
   "test": "metrics_match_sklearn_200_random_datasets",
   "status": "PASS",
   "detail": {
    "max_abs_diff": 4.440892098500626e-16
   }
  },
  {
   "test": "undefined_precision_is_nan",
   "status": "PASS"
  },
  {
   "test": "synthetic_shape",
   "status": "PASS",
   "detail": {
    "rows": 1352,
    "query_clusters": 750,
    "context_groups": 736,
    "cluster_size_min": 1,
    "cluster_size_max": 38
   }
  },
  {
   "test": "identity_resample_reproduces_point_estimates",
   "status": "PASS",
   "detail": {
    "max_abs_diff": 0.0
   }
  },
  {
   "test": "resampled_metrics_equal_expanded_row_sklearn",
   "status": "PASS",
   "detail": {
    "max_abs_diff": 1.1102230246251565e-16
   }
  },
  {
   "test": "row_total_denominator_differs_from_cluster_count_denominator",
   "status": "PASS",
   "detail": {
    "rows_in_replicate": 1302,
    "clusters_in_replicate": 750,
    "accuracy_with_wrong_denominator": 1.1573333333333333
   }
  },
  {
   "test": "fold_stratified_cluster_counts_fixed",
   "status": "PASS",
   "detail": {
    "per_fold_clusters": [
     150,
     150,
     150,
     150,
     150
    ]
   }
  },
  {
   "test": "fold_stratified_context_counts_fixed",
   "status": "PASS"
  },
  {
   "test": "query_clusters_nested_in_folds",
   "status": "PASS"
  },
  {
   "test": "context_clusters_nested_in_folds",
   "status": "PASS"
  },
  {
   "test": "bootstrap_mean_multiplicity_close_to_1",
   "status": "PASS",
   "detail": 1.0
  },
  {
   "test": "bootstrap_deterministic_given_seed",
   "status": "PASS"
  },
  {
   "test": "bootstrap_prefix_property_when_B_multiple_of_chunk",
   "status": "PASS"
  },
  {
   "test": "perm_pvalue_formula_hand_example",
   "status": "PASS",
   "detail": {
    "count": 4,
    "p": 0.5555555555555556,
    "expected": 0.5555555555555556
   }
  },
  {
   "test": "full_swap_exchanges_systems",
   "status": "PASS"
  },
  {
   "test": "zero_swap_is_observed",
   "status": "PASS"
  },
  {
   "test": "partial_swap_matches_explicit_row_swap",
   "status": "PASS"
  },
  {
   "test": "identical_systems_give_p_equal_1",
   "status": "PASS"
  },
  {
   "test": "permutation_null_rejection_rate_sane",
   "status": "PASS",
   "detail": {
    "rejection_rate_at_0.05_of_60_null_datasets": 0.08333333333333333,
    "ks_uniform_p": 0.404803725804157
   }
  },
  {
   "test": "holm_hand_worked_examples",
   "status": "PASS"
  },
  {
   "test": "holm_matches_statsmodels_optional",
   "status": "PASS"
  },
  {
   "test": "clustered_mcnemar_hand_example",
   "status": "PASS",
   "detail": {
    "statistic": 1.1428571428571428,
    "expected": 1.1428571428571428,
    "p_value": 0.28504940740260964
   }
  },
  {
   "test": "exact_mcnemar_matches_binomtest",
   "status": "PASS",
   "detail": {
    "b": 6,
    "c": 2,
    "n_discordant": 8,
    "p_value": 0.2890625,
    "note": "diagnostic only; assumes independent sentences, violated by query clustering"
   }
  },
  {
   "test": "bootstrap_ci_contains_point_estimate_synthetic",
   "status": "PASS"
  },
  {
   "test": "none_route_rows_have_zero_paired_difference",
   "status": "PASS"
  },
  {
   "test": "run_path_end_to_end_synthetic",
   "status": "PASS",
   "detail": {
    "n_stability_quantities": 265
   }
  },
  {
   "test": "large_B_run_extends_contract_run",
   "status": "PASS"
  },
  {
   "test": "compare_logic_synthetic",
   "status": "PASS",
   "detail": {
    "unperturbed": "PASS",
    "unperturbed_components": {
     "pooled_point_metrics": "PASS",
     "counts": "PASS",
     "fold_metrics": "PASS",
     "permutation_tests": "PASS",
     "bootstrap_cis": "PASS",
     "mcnemar": "PASS",
     "holm_decisions": "PASS"
    },
    "point_perturbed_component": "FAIL",
    "ci_perturbed_component": "FAIL"
   }
  },
  {
   "test": "freeze_guard_refuses_missing_manifest",
   "status": "PASS"
  },
  {
   "test": "write_guard_refuses_outside_dir",
   "status": "PASS"
  }
 ],
 "timing": {
  "data": {
   "rows": 1352,
   "query_clusters": 750,
   "context_groups": 736,
   "folds": 5,
   "judges": 3
  },
  "chunk": 10000,
  "B_10000": {
   "seconds_full_analysis": 0.92,
   "peak_traced_memory_mb": 139.4
  },
  "B_100000": {
   "seconds_full_analysis": 10.73,
   "peak_traced_memory_mb": 213.1
  },
  "estimated_total_run_seconds": 30.1,
  "note": "full_analysis = query-cluster bootstrap (all metrics), context-group bootstrap (all metrics), query-cluster permutation (4 metrics), context-group permutation (BA), 3 judges jointly; tracemalloc adds overhead, so seconds are conservative"
 },
 "n_tests": 30,
 "n_failed": 0,
 "status": "PASS",
 "script_sha256": "219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec",
 "environment": {
  "python": "3.13.1",
  "numpy": "2.5.3",
  "pandas": "3.0.6",
  "scipy": "1.18.1",
  "platform": "Windows-11-10.0.26200-SP0"
 }
}
```

## 4. Structural preflight report (preflight_report.json, verbatim)

```json
{
 "mode": "preflight",
 "created_utc": "2026-11-20T13:08:40Z",
 "script_sha256": "219a02975025ea8bdf4efd4a3517eb74f8d185306781cbd0f54018ea186eb7ec",
 "metrics_computed": false,
 "prediction_vs_gold_comparisons": false,
 "n_checks": 180,
 "n_failed": 0,
 "status": "PASS",
 "checks": [
  {
   "check": "sha256_canonical_matches_contract",
   "status": "PASS",
   "detail": "8ff748cee9d31600c4ac003b014c7e36d85d083c8300650c9a1c9b7ca3853ad1"
  },
  {
   "check": "sha256_assignments_matches_contract",
   "status": "PASS",
   "detail": "a5691dcb56fc793bd6356c27ce766fdbc930456176771f20713e53ae45f39164"
  },
  {
   "check": "sha256_routing_matches_contract",
   "status": "PASS",
   "detail": "2c280a21b2c22197e751165832685236c330577a634be7e453fef2076712b916"
  },
  {
   "check": "sha256_contract_json_matches_erratum",
   "status": "PASS",
   "detail": "d48b5946f2658c67bf133ed709f556aa9a339007d4845f1af24472a2689a77bb"
  },
  {
   "check": "sha256_contract_md_matches_erratum",
   "status": "PASS",
   "detail": "ea3622496ea554646f532a440fc421b073ad4929162a2dd4e69c17fe3c02772e"
  },
  {
   "check": "contract_status_frozen",
   "status": "PASS"
  },
  {
   "check": "contract_rule_is_REPLACE_V1",
   "status": "PASS"
  },
  {
   "check": "contract_ci_settings_match_locked",
   "status": "PASS"
  },
  {
   "check": "contract_perm_settings_match_locked",
   "status": "PASS"
  },
  {
   "check": "contract_expected_counts_match_locked",
   "status": "PASS"
  },
  {
   "check": "routing_manifest_status",
   "status": "PASS",
   "detail": "OUTER_TEST_ROUTING_AUDITED_PASS"
  },
  {
   "check": "routing_audit_pass_0_problems",
   "status": "PASS"
  },
  {
   "check": "nli_feature_audit_pass_0_failed_0_problems",
   "status": "PASS"
  },
  {
   "check": "ANI_verifier_audit_pass_0_failed_0_problems",
   "status": "PASS"
  },
  {
   "check": "ANI_audit_instruction_sha_matches_contract",
   "status": "PASS"
  },
  {
   "check": "CON_verifier_audit_pass_0_failed_0_problems",
   "status": "PASS"
  },
  {
   "check": "CON_audit_instruction_sha_matches_contract",
   "status": "PASS"
  },
  {
   "check": "canonical_rows_1352",
   "status": "PASS",
   "detail": 1352
  },
  {
   "check": "canonical_query_id_is_string",
   "status": "PASS"
  },
  {
   "check": "canonical_sentence_id_integer_dtype",
   "status": "PASS",
   "detail": "int64"
  },
  {
   "check": "canonical_language_already_normalised",
   "status": "PASS"
  },
  {
   "check": "canonical_sentence_key_unique",
   "status": "PASS"
  },
  {
   "check": "gold_value_set_and_counts_match_contract",
   "status": "PASS",
   "detail": {
    "Supported": 986,
    "Not Supported": 366
   }
  },
  {
   "check": "fine_grained_no_missing",
   "status": "PASS"
  },
  {
   "check": "assignments_rows_750",
   "status": "PASS",
   "detail": 750
  },
  {
   "check": "assignments_query_unique",
   "status": "PASS"
  },
  {
   "check": "assignments_query_key_formula",
   "status": "PASS"
  },
  {
   "check": "assignments_fold_values",
   "status": "PASS"
  },
  {
   "check": "assignments_150_queries_per_fold",
   "status": "PASS",
   "detail": {
    "0": 150,
    "1": 150,
    "2": 150,
    "3": 150,
    "4": 150
   }
  },
  {
   "check": "context_groups_736",
   "status": "PASS",
   "detail": 736
  },
  {
   "check": "context_group_within_single_fold",
   "status": "PASS"
  },
  {
   "check": "every_sentence_has_fold",
   "status": "PASS"
  },
  {
   "check": "assignment_n_sentence_rows_consistent",
   "status": "PASS"
  },
  {
   "check": "all_750_queries_have_sentences",
   "status": "PASS"
  },
  {
   "check": "rows_per_fold_match_contract",
   "status": "PASS",
   "detail": {
    "0": 274,
    "1": 277,
    "2": 271,
    "3": 261,
    "4": 269
   }
  },
  {
   "check": "query_cluster_within_single_fold",
   "status": "PASS"
  },
  {
   "check": "routing_rows_1352",
   "status": "PASS",
   "detail": 1352
  },
  {
   "check": "routing_query_id_is_string",
   "status": "PASS"
  },
  {
   "check": "routing_sentence_id_integer_dtype",
   "status": "PASS"
  },
  {
   "check": "routing_key_unique",
   "status": "PASS"
  },
  {
   "check": "routing_keys_equal_canonical_keys",
   "status": "PASS",
   "detail": {
    "left_only": 0,
    "right_only": 0
   }
  },
  {
   "check": "routing_fold_equals_split_fold",
   "status": "PASS"
  },
  {
   "check": "routing_query_key_equals_split",
   "status": "PASS"
  },
  {
   "check": "routing_context_group_equals_split",
   "status": "PASS"
  },
  {
   "check": "routing_values_allowed",
   "status": "PASS"
  },
  {
   "check": "route_counts_match_contract",
   "status": "PASS",
   "detail": {
    "ANI": 411,
    "NONE": 765,
    "CON": 176
   }
  },
  {
   "check": "routing_thresholds_match_contract",
   "status": "PASS"
  },
  {
   "check": "routing_rule_recomputes_stored_decision",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_fold0_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 274
   }
  },
  {
   "check": "baseline_local_qwen3_8b_fold1_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 277
   }
  },
  {
   "check": "baseline_local_qwen3_8b_fold2_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 271
   }
  },
  {
   "check": "baseline_local_qwen3_8b_fold3_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 261
   }
  },
  {
   "check": "baseline_local_qwen3_8b_fold4_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 269
   }
  },
  {
   "check": "baseline_local_qwen3_8b_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_no_missing_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_required_fields",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_fold_consistent_file_record_split",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_verdict_values_allowed",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_no_success_with_non_success_status",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_local_qwen3_8b_single_provider_model",
   "status": "PASS",
   "detail": [
    "('ollama', 'qwen3:8b')"
   ]
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold0_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 274,
    "baseline_failure": 22,
    "baseline_run_event": 2
   }
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold1_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 277,
    "baseline_failure": 24
   }
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold2_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 271
   }
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold3_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 261
   }
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold4_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 269,
    "baseline_run_event": 1
   }
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_no_missing_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_required_fields",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_fold_consistent_file_record_split",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_verdict_values_allowed",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_no_success_with_non_success_status",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_gemini_3_5_flash_lite_single_provider_model",
   "status": "PASS",
   "detail": [
    "('google_gemini', 'gemini-3.5-flash-lite')"
   ]
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold0_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 274,
    "baseline_failure": 164,
    "baseline_run_event": 4
   }
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold1_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 277,
    "baseline_run_event": 4
   }
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold2_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 271,
    "baseline_run_event": 5
   }
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold3_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 261,
    "baseline_run_event": 7
   }
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold4_record_types_known",
   "status": "PASS",
   "detail": {
    "baseline_judgment": 269,
    "baseline_run_event": 8
   }
  },
  {
   "check": "baseline_groq_gpt_oss_120b_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_no_missing_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_required_fields",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_fold_consistent_file_record_split",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_verdict_values_allowed",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_no_success_with_non_success_status",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "baseline_groq_gpt_oss_120b_single_provider_model",
   "status": "PASS",
   "detail": [
    "('groq', 'openai/gpt-oss-120b')"
   ]
  },
  {
   "check": "spec_local_qwen3_8b_ANI_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 411,
    "fajc_outer_test_verifier_failure|failure": 1
   }
  },
  {
   "check": "spec_local_qwen3_8b_ANI_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_success_count_411",
   "status": "PASS",
   "detail": 411
  },
  {
   "check": "spec_local_qwen3_8b_ANI_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_ANI_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 176
   }
  },
  {
   "check": "spec_local_qwen3_8b_CON_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_success_count_176",
   "status": "PASS",
   "detail": 176
  },
  {
   "check": "spec_local_qwen3_8b_CON_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_local_qwen3_8b_CON_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 411,
    "fajc_outer_test_verifier_failure|failure": 1
   }
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_success_count_411",
   "status": "PASS",
   "detail": 411
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_ANI_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 176,
    "fajc_outer_test_verifier_failure|failure": 1
   }
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_success_count_176",
   "status": "PASS",
   "detail": 176
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_gemini_3_5_flash_lite_CON_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 411,
    "fajc_outer_test_verifier_failure|failure": 4
   }
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_success_count_411",
   "status": "PASS",
   "detail": 411
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_ANI_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_record_types_known",
   "status": "PASS",
   "detail": {
    "fajc_outer_test_verifier_judgment|success": 176,
    "fajc_outer_test_verifier_failure|failure": 3
   }
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_no_duplicate_success",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_no_unexpected_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_no_missing_routed_key",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_success_count_176",
   "status": "PASS",
   "detail": 176
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_prompt_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_schema_version",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_verifier_or_route",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_judge_id",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_same_judge_provider_model",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_fold",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_cluster_ids",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_verdict_value",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "spec_groq_gpt_oss_120b_CON_instruction_sha256",
   "status": "PASS",
   "detail": 0
  },
  {
   "check": "identity_rows_3x1352",
   "status": "PASS",
   "detail": 4056
  },
  {
   "check": "identity_key_unique",
   "status": "PASS"
  },
  {
   "check": "identity_no_missing_vanilla",
   "status": "PASS"
  },
  {
   "check": "identity_routed_rows_have_specialist",
   "status": "PASS"
  },
  {
   "check": "identity_none_rows_have_no_specialist",
   "status": "PASS"
  },
  {
   "check": "identity_final_values_allowed",
   "status": "PASS"
  },
  {
   "check": "identity_none_final_equals_vanilla",
   "status": "PASS"
  },
  {
   "check": "identity_routed_final_equals_specialist",
   "status": "PASS"
  },
  {
   "check": "identity_specialist_rows_per_judge_587",
   "status": "PASS"
  }
 ],
 "structural_facts": {
  "gold_counts": {
   "Supported": 986,
   "Not Supported": 366
  },
  "context_groups_per_fold": {
   "0": 147,
   "1": 147,
   "2": 148,
   "3": 147,
   "4": 147
  },
  "queries_per_fold": {
   "0": 150,
   "1": 150,
   "2": 150,
   "3": 150,
   "4": 150
  },
  "query_cluster_size": {
   "min": 1,
   "max": 38,
   "mean": 1.8026666666666666
  },
  "context_cluster_size": {
   "min": 1,
   "max": 38,
   "mean": 1.8369565217391304
  },
  "route_counts_by_fold": {
   "0": {
    "ANI": 76,
    "CON": 18,
    "NONE": 180
   },
   "1": {
    "NONE": 146,
    "CON": 46,
    "ANI": 85
   },
   "2": {
    "NONE": 145,
    "ANI": 94,
    "CON": 32
   },
   "3": {
    "NONE": 145,
    "CON": 27,
    "ANI": 89
   },
   "4": {
    "NONE": 149,
    "CON": 53,
    "ANI": 67
   }
  },
  "baseline": {
   "local_qwen3_8b": {
    "per_fold": {
     "0": {
      "records": 274,
      "success_records": 274,
      "record_types": {
       "baseline_judgment": 274
      }
     },
     "1": {
      "records": 277,
      "success_records": 277,
      "record_types": {
       "baseline_judgment": 277
      }
     },
     "2": {
      "records": 271,
      "success_records": 271,
      "record_types": {
       "baseline_judgment": 271
      }
     },
     "3": {
      "records": 261,
      "success_records": 261,
      "record_types": {
       "baseline_judgment": 261
      }
     },
     "4": {
      "records": 269,
      "success_records": 269,
      "record_types": {
       "baseline_judgment": 269
      }
     }
    },
    "unique_success_keys": 1352
   },
   "gemini_3_5_flash_lite": {
    "per_fold": {
     "0": {
      "records": 298,
      "success_records": 274,
      "record_types": {
       "baseline_judgment": 274,
       "baseline_failure": 22,
       "baseline_run_event": 2
      }
     },
     "1": {
      "records": 301,
      "success_records": 277,
      "record_types": {
       "baseline_judgment": 277,
       "baseline_failure": 24
      }
     },
     "2": {
      "records": 271,
      "success_records": 271,
      "record_types": {
       "baseline_judgment": 271
      }
     },
     "3": {
      "records": 261,
      "success_records": 261,
      "record_types": {
       "baseline_judgment": 261
      }
     },
     "4": {
      "records": 270,
      "success_records": 269,
      "record_types": {
       "baseline_judgment": 269,
       "baseline_run_event": 1
      }
     }
    },
    "unique_success_keys": 1352
   },
   "groq_gpt_oss_120b": {
    "per_fold": {
     "0": {
      "records": 442,
      "success_records": 274,
      "record_types": {
       "baseline_judgment": 274,
       "baseline_failure": 164,
       "baseline_run_event": 4
      }
     },
     "1": {
      "records": 281,
      "success_records": 277,
      "record_types": {
       "baseline_judgment": 277,
       "baseline_run_event": 4
      }
     },
     "2": {
      "records": 276,
      "success_records": 271,
      "record_types": {
       "baseline_judgment": 271,
       "baseline_run_event": 5
      }
     },
     "3": {
      "records": 268,
      "success_records": 261,
      "record_types": {
       "baseline_judgment": 261,
       "baseline_run_event": 7
      }
     },
     "4": {
      "records": 277,
      "success_records": 269,
      "record_types": {
       "baseline_judgment": 269,
       "baseline_run_event": 8
      }
     }
    },
    "unique_success_keys": 1352
   }
  },
  "specialists": {
   "local_qwen3_8b": {
    "ANI": {
     "records": 412,
     "success_records": 411,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 411,
      "fajc_outer_test_verifier_failure|failure": 1
     }
    },
    "CON": {
     "records": 176,
     "success_records": 176,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 176
     }
    }
   },
   "gemini_3_5_flash_lite": {
    "ANI": {
     "records": 412,
     "success_records": 411,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 411,
      "fajc_outer_test_verifier_failure|failure": 1
     }
    },
    "CON": {
     "records": 177,
     "success_records": 176,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 176,
      "fajc_outer_test_verifier_failure|failure": 1
     }
    }
   },
   "groq_gpt_oss_120b": {
    "ANI": {
     "records": 415,
     "success_records": 411,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 411,
      "fajc_outer_test_verifier_failure|failure": 4
     }
    },
    "CON": {
     "records": 179,
     "success_records": 176,
     "record_types": {
      "fajc_outer_test_verifier_judgment|success": 176,
      "fajc_outer_test_verifier_failure|failure": 3
     }
    }
   }
  },
  "identity_table_sha256": "cc689c151fb69d8fe8a19ecb812e7f138939dfbde0133e31bc4ffe98608aaf6c",
  "identity_columns": [
   "judge_id",
   "outer_fold",
   "language",
   "query_id",
   "sentence_id",
   "query_key",
   "context_group_id",
   "route",
   "gold_factuality",
   "gold_fine_grained_factuality",
   "vanilla_verdict",
   "specialist_verdict",
   "fajc_verdict"
  ]
 },
 "seconds": 1.17,
 "environment": {
  "python": "3.13.1",
  "numpy": "2.5.3",
  "pandas": "3.0.6",
  "scipy": "1.18.1",
  "platform": "Windows-11-10.0.26200-SP0"
 }
}
```
