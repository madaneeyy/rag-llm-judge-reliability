# MEMERAG-EXT Raw-to-Majority Verification

This report independently compares the five raw annotator labels against the supplied majority-vote files.

## Definitions

- **Strict majority:** one label receives at least 3 of 5 votes.
- **Unique plurality:** one label has the highest vote count but fewer than 3 votes.
- **Top tie:** multiple labels share the highest vote count.
- **Supplied-not-top:** the released majority label is not among the highest-count raw labels.

## EN

- Raw file: `<PROJECT_ROOT>\data\raw\memerag\en.jsonl`
- Majority file: `<PROJECT_ROOT>\data\raw\memerag\en_majority.jsonl`
- Raw queries: 150
- Majority queries: 150
- Sentence rows: 226
- Structural mismatches: 0
- Raw label-length errors: 0

### factuality

- Strict majority: 226
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 226
- Supplied label is NOT top-ranked: 0

### relevance

- Strict majority: 226
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 226
- Supplied label is NOT top-ranked: 0

### fine_grained_factuality

- Strict majority: 170
- Unique plurality (<3 votes): 20
- Top ties: 36
- Supplied label is top-ranked: 225
- Supplied label is NOT top-ranked: 1

### Unique-plurality mismatches

- query=2261, sentence=2, field=fine_grained_factuality, raw=['Logical conclusion', 'Wrong reasoning', 'Logical conclusion', 'Contradiction', 'Adds new information'], expected=Logical conclusion, supplied=Wrong reasoning, top_count=2

## DE

- Raw file: `<PROJECT_ROOT>\data\raw\memerag\de.jsonl`
- Majority file: `<PROJECT_ROOT>\data\raw\memerag\de_majority.jsonl`
- Raw queries: 150
- Majority queries: 150
- Sentence rows: 272
- Structural mismatches: 0
- Raw label-length errors: 0

### factuality

- Strict majority: 272
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 272
- Supplied label is NOT top-ranked: 0

### relevance

- Strict majority: 267
- Unique plurality (<3 votes): 0
- Top ties: 5
- Supplied label is top-ranked: 272
- Supplied label is NOT top-ranked: 0

### fine_grained_factuality

- Strict majority: 225
- Unique plurality (<3 votes): 23
- Top ties: 24
- Supplied label is top-ranked: 270
- Supplied label is NOT top-ranked: 2

### Unique-plurality mismatches

- query=3140050#0, sentence=1, field=fine_grained_factuality, raw=['Logical conclusion', 'Adds new information', 'Logical conclusion', 'Nuance shift', 'Contradiction'], expected=Logical conclusion, supplied=Adds new information, top_count=2
- query=9617132#0, sentence=0, field=fine_grained_factuality, raw=['Mis-referencing', 'Direct paraphrase', 'Contradiction', 'Adds new information', 'Direct paraphrase'], expected=Direct paraphrase, supplied=Mis-referencing, top_count=2

## ES

- Raw file: `<PROJECT_ROOT>\data\raw\memerag\es.jsonl`
- Majority file: `<PROJECT_ROOT>\data\raw\memerag\es_majority.jsonl`
- Raw queries: 150
- Majority queries: 150
- Sentence rows: 276
- Structural mismatches: 0
- Raw label-length errors: 0

### factuality

- Strict majority: 276
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 276
- Supplied label is NOT top-ranked: 0

### relevance

- Strict majority: 276
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 276
- Supplied label is NOT top-ranked: 0

### fine_grained_factuality

- Strict majority: 215
- Unique plurality (<3 votes): 16
- Top ties: 45
- Supplied label is top-ranked: 276
- Supplied label is NOT top-ranked: 0

## FR

- Raw file: `<PROJECT_ROOT>\data\raw\memerag\fr.jsonl`
- Majority file: `<PROJECT_ROOT>\data\raw\memerag\fr_majority.jsonl`
- Raw queries: 150
- Majority queries: 150
- Sentence rows: 370
- Structural mismatches: 0
- Raw label-length errors: 0

### factuality

- Strict majority: 370
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 370
- Supplied label is NOT top-ranked: 0

### relevance

- Strict majority: 369
- Unique plurality (<3 votes): 0
- Top ties: 1
- Supplied label is top-ranked: 370
- Supplied label is NOT top-ranked: 0

### fine_grained_factuality

- Strict majority: 309
- Unique plurality (<3 votes): 21
- Top ties: 40
- Supplied label is top-ranked: 369
- Supplied label is NOT top-ranked: 1

### Unique-plurality mismatches

- query=12387616#0, sentence=5, field=fine_grained_factuality, raw=['Other mistake', 'Other', 'Other', 'Adds new information', 'Wrong reasoning'], expected=Other, supplied=Other mistake, top_count=2

## HI

- Raw file: `<PROJECT_ROOT>\data\raw\memerag\hi.jsonl`
- Majority file: `<PROJECT_ROOT>\data\raw\memerag\hi_majority.jsonl`
- Raw queries: 150
- Majority queries: 150
- Sentence rows: 208
- Structural mismatches: 0
- Raw label-length errors: 0

### factuality

- Strict majority: 208
- Unique plurality (<3 votes): 0
- Top ties: 0
- Supplied label is top-ranked: 208
- Supplied label is NOT top-ranked: 0

### relevance

- Strict majority: 205
- Unique plurality (<3 votes): 0
- Top ties: 3
- Supplied label is top-ranked: 208
- Supplied label is NOT top-ranked: 0

### fine_grained_factuality

- Strict majority: 160
- Unique plurality (<3 votes): 19
- Top ties: 29
- Supplied label is top-ranked: 208
- Supplied label is NOT top-ranked: 0

## Overall Summary

- Languages checked: **5**
- Sentence rows checked: **1352**
- Structural mismatches: **0**
- Raw label-length errors: **0**
- Supplied labels not top-ranked: **4**

## Decision

REVIEW REQUIRED: the files are structurally consistent and contain five raw annotations per label, but some supplied labels are not among the top-ranked raw labels. These cases must be understood/documented before treating the fine-grained labels as verified gold labels.
