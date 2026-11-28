"""Gap 3: text-overlap (contamination) scan between the documented NLI fine-tuning
corpora of MoritzLaurer/mDeBERTa-v3-base-mnli-xnli and the MEMERAG-Ext benchmark.

Run with:  .venv\\Scripts\\python.exe -I <this script> --project-root <PROJECT_ROOT>

Read-only with respect to project files. Reads the downloaded archives directly via
zipfile (no code from the archives is executed). Reads ONLY the benchmark columns
language, query_id, sentence_id, sentence, context_json (no gold/label columns).
NLI gold labels are likewise never read into the analysis (only text/id fields kept).

Outputs (to the directory of this script):
  overlap_results.json, flagged_pairs.csv
"""
import argparse
import bisect
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import unicodedata
import zipfile
from collections import defaultdict

import pandas as pd

# ----------------------------------------------------------------------------- params
PARAMS = {
    "normalization_norm": "unicodedata NFKC -> str.casefold -> collapse all whitespace runs to one space -> strip",
    "normalization_alnum": "norm variant, then every char whose Unicode category starts with 'P' (punctuation) or 'S' (symbol) "
                           "replaced by a space, whitespace collapsed, strip. Combining marks (M*, e.g. Devanagari matras/virama) "
                           "are kept; Devanagari danda (U+0964/0965, category Po) is removed. No transliteration.",
    "tokenization": "whitespace split of the alnum variant",
    "shingle_n_sentence": 5,
    "shingle_n_passage": 8,
    "shingle_containment_threshold": 0.5,
    "containment_definition": "benchmark-side: |distinct shared shingles| / |distinct benchmark-unit shingles|; "
                              "corpus-side (secondary): |shared| / |distinct corpus-text shingles|",
    "char_ngram": 5,
    "char_jaccard_threshold": 0.8,
    "char_jaccard_text": "norm variant (punctuation kept) character 5-grams, set Jaccard",
    "candidate_generation": "inverted index over benchmark shingles; a (benchmark unit, corpus text) pair is a candidate iff it shares >=1 shingle",
    "substring_containment": "token-boundary containment on the alnum variant: ' '+a+' ' in ' '+b+' '",
    "substring_min_tokens_for_flag": 5,
    "substring_note": "containment hits where the contained text has < 5 alnum tokens are counted but not flagged (short generic strings)",
}
N_SENT = PARAMS["shingle_n_sentence"]
N_PASS = PARAMS["shingle_n_passage"]
THR = PARAMS["shingle_containment_threshold"]
JTHR = PARAMS["char_jaccard_threshold"]
MIN_TOK = PARAMS["substring_min_tokens_for_flag"]


def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


def alnum(n):
    out = [" " if unicodedata.category(ch)[0] in "PS" else ch for ch in n]
    return re.sub(r"\s+", " ", "".join(out)).strip()


def shingles(tokens, n):
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def char_grams(s, k=5):
    return {s[i:i + k] for i in range(len(s) - k + 1)} if len(s) >= k else ({s} if s else set())


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def trunc(s, k=220):
    s = s.replace("\n", " ")
    return s if len(s) <= k else s[:k] + "..."


# ----------------------------------------------------------------------------- loading
def load_benchmark(path):
    cols = ["language", "query_id", "sentence_id", "sentence", "context_json"]
    df = pd.read_parquet(path, columns=cols)
    units = []  # dicts: uid, type, language, raw, ref
    for r in df.itertuples(index=False):
        units.append({"type": "sentence", "language": r.language, "raw": r.sentence,
                      "ref": f"{r.query_id}|{r.sentence_id}"})
    seen = {}
    for r in df.itertuples(index=False):
        ctx = json.loads(r.context_json)
        for j, c in enumerate(ctx):
            key = (r.language, c["text"])
            if key not in seen:
                seen[key] = len(units)
                units.append({"type": "passage", "language": r.language, "raw": c["text"],
                              "ref": f"{r.query_id}|ctx{j}"})
    for i, u in enumerate(units):
        u["uid"] = i
        u["norm"] = norm(u["raw"])
        u["alnum"] = alnum(u["norm"])
        u["tokens"] = u["alnum"].split()
    return df.shape[0], df["query_id"].nunique(), units


def load_mnli(zip_path):
    """Returns dict split -> list of (pairID, genre, premise, hypothesis)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for split, fname in [("mnli_train", "multinli_1.0_train.jsonl"),
                             ("mnli_dev_matched", "multinli_1.0_dev_matched.jsonl"),
                             ("mnli_dev_mismatched", "multinli_1.0_dev_mismatched.jsonl")]:
            member = [n for n in names if n.endswith("/" + fname) or n == fname]
            assert len(member) == 1, (fname, member)
            rows = []
            with z.open(member[0]) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    rows.append((d["pairID"], d.get("genre", ""), d["sentence1"], d["sentence2"]))
            out[split] = rows
    return out


def load_xnli(zip_path):
    """Returns dict split -> list of (pairID, language, premise, hypothesis)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for split, fname in [("xnli_dev", "xnli.dev.tsv"), ("xnli_test", "xnli.test.tsv")]:
            member = [n for n in names if n.endswith("/" + fname) or n == fname]
            assert len(member) == 1, (fname, member)
            with z.open(member[0]) as fh:
                df = pd.read_csv(fh, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False,
                                 usecols=["language", "sentence1", "sentence2", "pairID"], encoding="utf-8")
            out[split] = list(zip(df["pairID"], df["language"], df["sentence1"], df["sentence2"]))
    return out


# ----------------------------------------------------------------------------- scan
def scan_corpus(cname, rows, is_xnli, bench, idx, out_pairs, counts):
    """rows: (pairID, genre_or_lang, premise, hypothesis)."""
    for field_i, field in [(2, "premise"), (3, "hypothesis")]:
        t0 = time.time()
        # unique texts with provenance
        texts = {}
        for r in rows:
            t = r[field_i]
            e = texts.get(t)
            if e is None:
                texts[t] = [1, r[0], {r[1]} if is_xnli else set()]
            else:
                e[0] += 1
                if is_xnli:
                    e[2].add(r[1])
        tlist = list(texts.keys())
        meta = {"rows": len(rows), "unique_texts": len(tlist)}
        norm_list = [norm(t) for t in tlist]
        aln_list = [alnum(n) for n in norm_list]
        tok_list = [a.split() for a in aln_list]
        meta["unique_texts_with_zero_alnum_tokens"] = sum(1 for t in tok_list if not t)

        raw_map = defaultdict(list)
        norm_map = defaultdict(list)
        aln_map = defaultdict(list)
        for i in range(len(tlist)):
            raw_map[tlist[i]].append(i)
            norm_map[norm_list[i]].append(i)
            if aln_list[i]:
                aln_map[aln_list[i]].append(i)

        hits = {}  # (uid, ci) -> dict of flags

        def hit(uid, ci):
            k = (uid, ci)
            h = hits.get(k)
            if h is None:
                h = hits[k] = {}
            return h

        # exact matches
        for u in bench:
            for ci in raw_map.get(u["raw"], ()):
                hit(u["uid"], ci)["exact_raw"] = True
            for ci in norm_map.get(u["norm"], ()):
                hit(u["uid"], ci)["exact_norm"] = True
            if u["alnum"]:
                for ci in aln_map.get(u["alnum"], ()):
                    hit(u["uid"], ci)["exact_alnum"] = True

        # shingle candidates
        shared = defaultdict(int)  # (uid, ci) -> distinct shared shingles
        corpus_sh_count = {}
        for ci, toks in enumerate(tok_list):
            if len(toks) >= N_SENT:
                s5 = shingles(toks, N_SENT)
                for s in s5:
                    for uid in idx["sent5"].get(s, ()):
                        shared[(uid, ci)] += 1
                corpus_sh_count[(ci, N_SENT)] = len(s5)
            if len(toks) >= N_PASS:
                s8 = shingles(toks, N_PASS)
                for s in s8:
                    for uid in idx["pass8"].get(s, ()):
                        shared[(uid, ci)] += 1
                corpus_sh_count[(ci, N_PASS)] = len(s8)

        # corpus text contained in benchmark unit (token boundary), via first-k-gram index
        short_corpus_in_bench_pairs = 0
        short_corpus_in_bench_texts = set()
        for ci, toks in enumerate(tok_list):
            m = len(toks)
            if m == 0:
                continue
            k = min(m, 5)
            key = " ".join(toks[:k])
            cands = idx["gram"][k].get(key)
            if not cands:
                continue
            needle = " " + aln_list[ci] + " "
            for uid in cands:
                if m <= 5 or needle in idx["padded"][uid]:
                    if m < MIN_TOK:
                        short_corpus_in_bench_pairs += 1
                        short_corpus_in_bench_texts.add(ci)
                    else:
                        hit(uid, ci)["corpus_in_bench"] = True
        meta["short_corpus_text_in_bench_pairs_unflagged"] = short_corpus_in_bench_pairs
        meta["short_corpus_text_in_bench_distinct_corpus_texts_unflagged"] = len(short_corpus_in_bench_texts)

        # benchmark unit contained in corpus text
        short_bench_in_corpus_pairs = 0
        short_bench_in_corpus_units = set()
        # (a) units with enough tokens for shingles: candidates with full shingle coverage
        for (uid, ci), c in shared.items():
            u = bench[uid]
            n = N_SENT if u["type"] == "sentence" else N_PASS
            if c == idx["nsh"][uid] and (" " + u["alnum"] + " ") in (" " + aln_list[ci] + " "):
                hit(uid, ci)["bench_in_corpus"] = True
        # (b) units too short for shingles: big-string search
        short_units = [u for u in bench if u["tokens"] and
                       len(u["tokens"]) < (N_SENT if u["type"] == "sentence" else N_PASS)]
        if short_units:
            big = "\n".join(" " + a + " " for a in aln_list)
            starts = []
            pos = 0
            for a in aln_list:
                starts.append(pos)
                pos += len(a) + 3
            for u in short_units:
                needle = " " + u["alnum"] + " "
                p = big.find(needle)
                while p != -1:
                    ci = bisect.bisect_right(starts, p) - 1
                    if len(u["tokens"]) < MIN_TOK:
                        short_bench_in_corpus_pairs += 1
                        short_bench_in_corpus_units.add(u["uid"])
                    else:
                        hit(u["uid"], ci)["bench_in_corpus"] = True
                    p = big.find(needle, p + 1)
        meta["short_bench_unit_in_corpus_pairs_unflagged"] = short_bench_in_corpus_pairs
        meta["short_bench_unit_in_corpus_distinct_units_unflagged"] = len(short_bench_in_corpus_units)

        # shingle containment + char jaccard over candidates
        meta["candidate_pairs_sharing_ge1_shingle"] = len(shared)
        cg_cache = {}
        for (uid, ci), c in shared.items():
            u = bench[uid]
            n = N_SENT if u["type"] == "sentence" else N_PASS
            bc = c / idx["nsh"][uid]
            cc = c / corpus_sh_count[(ci, n)]
            if uid not in cg_cache:
                cg_cache[uid] = char_grams(u["norm"])
            jac = jaccard(cg_cache[uid], char_grams(norm_list[ci]))
            flags = {}
            if bc >= THR:
                flags["shingle_bench_containment"] = True
            if cc >= THR:
                flags["shingle_corpus_containment"] = True
            if jac >= JTHR:
                flags["char5_jaccard"] = True
            if flags or (uid, ci) in hits:
                h = hit(uid, ci)
                h.update(flags)
                h["_bc"], h["_cc"], h["_jac"], h["_shared"] = bc, cc, jac, c

        # fill metrics for exact/containment-only hits
        for (uid, ci), h in hits.items():
            if "_jac" not in h:
                h["_jac"] = jaccard(char_grams(bench[uid]["norm"]), char_grams(norm_list[ci]))
                h.setdefault("_bc", None)
                h.setdefault("_cc", None)
                h.setdefault("_shared", 0)

        flag_keys = ["exact_raw", "exact_norm", "exact_alnum", "bench_in_corpus", "corpus_in_bench",
                     "shingle_bench_containment", "shingle_corpus_containment", "char5_jaccard"]
        # counts per bench type x language
        per = defaultdict(lambda: {k: set() for k in flag_keys + ["any"]})
        for (uid, ci), h in hits.items():
            fl = [k for k in flag_keys if h.get(k)]
            if not fl:
                continue
            u = bench[uid]
            key = (u["type"], u["language"])
            for k in fl:
                per[key][k].add(uid)
            per[key]["any"].add(uid)
            cnt, pid, langs = texts[tlist[ci]]
            out_pairs.append({
                "corpus": cname, "corpus_field": field,
                "documented_training_data": cname in ("mnli_train", "xnli_dev"),
                "bench_unit_type": u["type"], "bench_language": u["language"], "bench_ref": u["ref"],
                "corpus_example_pairID": pid, "corpus_text_occurrences": cnt,
                "corpus_languages": ";".join(sorted(langs)) if langs else ("en" if not is_xnli else ""),
                "flags": ";".join(fl),
                "bench_tokens": len(u["tokens"]), "corpus_tokens": len(tok_list[ci]),
                "shared_shingles": h["_shared"],
                "bench_shingle_containment": None if h["_bc"] is None else round(h["_bc"], 4),
                "corpus_shingle_containment": None if h["_cc"] is None else round(h["_cc"], 4),
                "char5_jaccard": round(h["_jac"], 4),
                "bench_text": trunc(u["raw"]), "corpus_text": trunc(tlist[ci]),
            })
        counts_field = {}
        for btype in ("sentence", "passage"):
            for lang in sorted({u["language"] for u in bench}):
                d = per.get((btype, lang))
                counts_field[f"{btype}|{lang}"] = {
                    "n_units": idx["n_units"][(btype, lang)],
                    **{f"units_flagged_{k}": (len(d[k]) if d else 0) for k in flag_keys + ["any"]},
                }
        meta["seconds"] = round(time.time() - t0, 1)
        counts[cname][field] = {"meta": meta, "units_flagged": counts_field}
        print(f"[{cname}/{field}] unique={len(tlist)} cand={len(shared)} flagged_pairs="
              f"{sum(1 for h in hits.values() if any(h.get(k) for k in flag_keys))} {meta['seconds']}s", flush=True)


def build_index(bench):
    idx = {"sent5": defaultdict(list), "pass8": defaultdict(list), "nsh": {},
           "gram": {k: defaultdict(set) for k in range(1, 6)}, "padded": {}, "n_units": defaultdict(int)}
    for u in bench:
        toks = u["tokens"]
        idx["n_units"][(u["type"], u["language"])] += 1
        idx["padded"][u["uid"]] = " " + u["alnum"] + " "
        if u["type"] == "sentence":
            sh = shingles(toks, N_SENT)
            for s in sh:
                idx["sent5"][s].append(u["uid"])
        else:
            sh = shingles(toks, N_PASS)
            for s in sh:
                idx["pass8"][s].append(u["uid"])
        idx["nsh"][u["uid"]] = len(sh)
        for k in range(1, 6):
            for i in range(len(toks) - k + 1):
                idx["gram"][k][" ".join(toks[i:i + k])].add(u["uid"])
    return idx


_SG = "short generic string"
_BP = "boilerplate/common phrase"
MANUAL_CLASSIFICATION = {
    ("mnli_train", "hypothesis", "2635|ctx4", "72792e"): (_SG, "5-token interjection 'And at the same time!' occurs inside a Wikipedia passage; no shared content"),
    ("mnli_train", "hypothesis", "1859|0", "76121c"): (_SG, "4-token answer 'No, it is not.' equals hypothesis 'No it is not.' after punctuation stripping"),
    ("mnli_train", "premise", "2101|ctx3", "77163n"): (_SG, "5-token fragment 'And in the United States.' inside passage"),
    ("mnli_train", "premise", "402|ctx0", "107797n"): (_SG, "5-token phrase 'how do you do it' inside passage"),
    ("mnli_train", "premise", "415|ctx2", "130954e"): (_SG, "5-token fragment 'According to the U.S.' inside passage"),
    ("mnli_train", "premise", "2101|0", "77163n"): (_SG, "5-token fragment 'And in the United States.' inside a 12-token answer sentence; 1 shared 5-gram"),
    ("xnli_test", "hypothesis", "1039797#0|0", "1181"): (_BP, "shared French template 'Il n'y a pas de' (2 5-grams); corpus-side containment only"),
    ("xnli_test", "hypothesis", "1039797#0|0", "4403"): (_BP, "shared French template 'Il n'y a pas de'; corpus-side containment only"),
    ("xnli_test", "hypothesis", "12582664#0|0", "1181"): (_BP, "shared French template 'Il n'y a pas de'; corpus-side containment only"),
    ("xnli_test", "hypothesis", "12582664#0|0", "4403"): (_BP, "shared French template 'Il n'y a pas de'; corpus-side containment only"),
    ("xnli_test", "hypothesis", "14378647#0|0", "1181"): (_BP, "shared French template 'Il n'y a pas de'; corpus-side containment only"),
    ("xnli_test", "hypothesis", "14378647#0|0", "4403"): (_BP, "shared French template 'Il n'y a pas de'; corpus-side containment only"),
}


def build_controls(mnli_train, xnli_dev, bench):
    """Synthetic positive controls (never mixed into benchmark results)."""
    prem = next(r[2] for r in mnli_train[1000:] if 15 <= len(r[2].split()) <= 30)
    hyp = next(r[3] for r in mnli_train[5000:] if 8 <= len(r[3].split()) <= 15)
    hi = next(r[2] for r in xnli_dev if r[1] == "hi" and len(r[2].split()) >= 12)
    de = next(r[2] for r in xnli_dev if r[1] == "de" and len(r[2].split()) >= 12)
    w = prem.split()
    w_mod = w[:]
    w_mod[len(w) // 2] = "zzzplaceholder"
    host = next(u["raw"] for u in bench if u["type"] == "passage" and u["language"] == "EN" and len(u["tokens"]) > 60)
    specs = [
        ("CTRL1_exact_premise", "sentence", prem, ["exact_raw"]),
        # CTRL2a deletes punctuation (Malaysia's -> MALAYSIAS); our alnum variant REPLACES punctuation
        # with a space (malaysia s), so exact_alnum is expected to MISS this; documents a known limitation.
        ("CTRL2a_case_punct_DELETED_variant", "sentence", "  " + re.sub(r"[^\w\s]", "", prem).upper() + " !! ", ["exact_alnum"]),
        ("CTRL2b_case_punct_SPACED_variant", "sentence", "  " + re.sub(r"[^\w\s]", " ", prem).upper() + " !! ", ["exact_alnum"]),
        ("CTRL3_one_word_substituted", "sentence", " ".join(w_mod), ["shingle_bench_containment", "char5_jaccard"]),
        ("CTRL4_premise_embedded_in_passage", "passage", host + " " + prem + " " + host[:200], ["corpus_in_bench", "shingle_corpus_containment"]),
        ("CTRL5_hypothesis_embedded_in_longer_sentence", "sentence", "As reported, " + hyp.rstrip(".") + " according to sources.", ["corpus_in_bench"]),
        ("CTRL6_xnli_hi_exact", "sentence", hi, ["exact_raw"]),
        ("CTRL7_xnli_hi_danda_removed_nfkc", "sentence", unicodedata.normalize("NFKD", hi.replace("।", "")), ["exact_alnum", "exact_norm"]),
        ("CTRL8_xnli_de_prefix_truncated", "sentence", " ".join(de.split()[2:]), ["bench_in_corpus", "shingle_bench_containment"]),
    ]
    units = []
    for i, (ref, t, raw, exp) in enumerate(specs):
        n = norm(raw)
        a = alnum(n)
        units.append({"uid": i, "type": t, "language": "CTRL", "raw": raw, "ref": ref, "norm": n,
                      "alnum": a, "tokens": a.split(), "expect": exp})
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    args = ap.parse_args()
    root = args.project_root
    here = os.path.join(root, "experiments", "runs", "research_validation_v1_0", "gap3_nli_overlap")
    raw = os.path.join(root, "data", "raw", "nli_provenance_v1_0")
    bench_path = os.path.join(root, "data", "processed", "memerag_ext_canonical.parquet")

    n_sent_rows, n_queries, bench = load_benchmark(bench_path)
    idx = build_index(bench)
    bench_summary = {
        "path": "data/processed/memerag_ext_canonical.parquet",
        "sha256": hashlib.sha256(open(bench_path, "rb").read()).hexdigest(),
        "columns_read": ["language", "query_id", "sentence_id", "sentence", "context_json"],
        "sentence_rows": n_sent_rows, "queries": n_queries,
        "units_by_type_language": {f"{t}|{l}": c for (t, l), c in sorted(idx["n_units"].items())},
        "unique_passages_definition": "unique (language, raw passage text)",
        "units_too_short_for_shingles": {
            "sentences_lt_5_tokens": sum(1 for u in bench if u["type"] == "sentence" and len(u["tokens"]) < N_SENT),
            "passages_lt_8_tokens": sum(1 for u in bench if u["type"] == "passage" and len(u["tokens"]) < N_PASS),
            "units_with_0_alnum_tokens": sum(1 for u in bench if not u["tokens"]),
        },
        "sentence_tokens_min_median_max": None, "passage_tokens_min_median_max": None,
    }
    import statistics
    for t in ("sentence", "passage"):
        L = sorted(len(u["tokens"]) for u in bench if u["type"] == t)
        bench_summary[f"{t}_tokens_min_median_max"] = [L[0], statistics.median(L), L[-1]]
    print(json.dumps(bench_summary, indent=1), flush=True)

    mnli = load_mnli(os.path.join(raw, "multinli_1.0.zip"))
    xnli = load_xnli(os.path.join(raw, "XNLI-1.0.zip"))
    row_counts = {k: len(v) for k, v in {**mnli, **xnli}.items()}
    xnli_lang_counts = {}
    for k, v in xnli.items():
        c = defaultdict(int)
        for r in v:
            c[r[1]] += 1
        xnli_lang_counts[k] = dict(sorted(c.items()))
    print(row_counts, xnli_lang_counts, flush=True)

    counts = defaultdict(dict)
    pairs = []
    for cname, rows in mnli.items():
        scan_corpus(cname, rows, False, bench, idx, pairs, counts)
    for cname, rows in xnli.items():
        scan_corpus(cname, rows, True, bench, idx, pairs, counts)

    # ---- manual classification (assigned after reading every flagged pair; keyed on
    # corpus, field, bench_ref, corpus pairID). Unknown keys -> "UNCLASSIFIED".
    for p in pairs:
        key = (p["corpus"], p["corpus_field"], p["bench_ref"], str(p["corpus_example_pairID"]))
        cat, note = MANUAL_CLASSIFICATION.get(key, ("UNCLASSIFIED", "not yet inspected"))
        p["classification"] = cat
        p["classification_note"] = note

    # ---- positive controls: synthetic units built from corpus text, scanned with the
    # identical code path, to show the detectors fire on known overlap.
    controls = build_controls(mnli["mnli_train"], xnli["xnli_dev"], bench)
    cidx = build_index(controls)
    cpairs, ccounts = [], defaultdict(dict)
    scan_corpus("mnli_train", mnli["mnli_train"], False, controls, cidx, cpairs, ccounts)
    scan_corpus("xnli_dev", xnli["xnli_dev"], True, controls, cidx, cpairs, ccounts)
    ctrl_report = []
    for c in controls:
        got = sorted({f for p in cpairs if p["bench_ref"] == c["ref"] for f in p["flags"].split(";")})
        ctrl_report.append({"control": c["ref"], "type": c["type"], "expected_any_of": c["expect"],
                            "flags_observed": got, "detected": bool(set(c["expect"]) & set(got)),
                            "detected_by_any_flag": bool(got),
                            "text": trunc(c["raw"], 160)})
    print("controls:", json.dumps(ctrl_report, ensure_ascii=True, indent=1), flush=True)

    fields = list(pairs[0].keys()) if pairs else ["corpus"]
    pairs.sort(key=lambda p: (not p["documented_training_data"], p["corpus"], p["corpus_field"],
                              p["bench_unit_type"], p["bench_language"], p["bench_ref"]))
    with open(os.path.join(here, "flagged_pairs.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in pairs:
            w.writerow(p)

    flag_tally = defaultdict(lambda: defaultdict(int))
    for p in pairs:
        for f in p["flags"].split(";"):
            flag_tally[p["corpus"]][f] += 1
    res = {
        "params": PARAMS,
        "benchmark": bench_summary,
        "corpus_row_counts": row_counts,
        "xnli_language_row_counts": xnli_lang_counts,
        "documented_training_corpora": ["mnli_train", "xnli_dev"],
        "secondary_not_documented_as_training": ["mnli_dev_matched", "mnli_dev_mismatched", "xnli_test"],
        "counts": counts,
        "flagged_pair_total": len(pairs),
        "flagged_pair_tally_by_corpus_and_flag": {k: dict(v) for k, v in flag_tally.items()},
        "flagged_pair_tally_by_classification": dict(
            (k, int(v)) for k, v in pd.Series([p["classification"] for p in pairs]).value_counts().items()) if pairs else {},
        "positive_controls": ctrl_report,
        "positive_controls_all_detected_by_expected_flag": all(c["detected"] for c in ctrl_report),
        "positive_controls_all_detected_by_any_flag": all(c["detected_by_any_flag"] for c in ctrl_report),
        "python": sys.version,
        "pandas": pd.__version__,
    }
    with open(os.path.join(here, "overlap_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print("flagged pairs:", len(pairs), json.dumps(res["flagged_pair_tally_by_corpus_and_flag"]))


if __name__ == "__main__":
    main()
