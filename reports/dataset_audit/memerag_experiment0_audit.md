# MEMERAG-EXT Experiment 0 Dataset Audit

This report is generated automatically.

## Required files
- en.jsonl: present
- en_majority.jsonl: present
- de.jsonl: present
- de_majority.jsonl: present
- es.jsonl: present
- es_majority.jsonl: present
- fr.jsonl: present
- fr_majority.jsonl: present
- hi.jsonl: present
- hi_majority.jsonl: present

## Majority-vote counts

- en: 226
- de: 272
- es: 276
- fr: 370
- hi: 208

- total unique sentence rows loaded: 1352
- unique query IDs: 750

## Duplicate audit

- duplicate sentence keys: 0

## Missing-value audit

- query_id: 0 missing
- sentence_id: 0 missing
- question: 0 missing
- context: 0 missing
- sentence: 0 missing
- factuality: 0 missing
- fine_grained_factuality: 0 missing

## Factuality distribution

- Supported: 986
- Not Supported: 366

## Fine-grained factuality distribution

- Direct paraphrase: 456
- Logical conclusion: 404
- Adds new information: 233
- Other: 126
- Contradiction: 86
- Mis-referencing: 13
- Nuance shift: 11
- Wrong reasoning: 11
- Other mistake: 7
- Opinion as fact: 5

## Primary failure strata

- Adds new information: N=233
- Contradiction: N=86

## Exploratory failure strata

- Wrong reasoning: N=11
- Mis-referencing: N=13
- Nuance shift: N=11
- Opinion as fact: N=5
- Other mistake: N=7

## SHA-256 file hashes

- `de.jsonl`: `ebf085cf2c9a3cdc4a495aba3e4c21a890209fafcda49852166a3045d3cf7118`
- `de_majority.jsonl`: `0ea3d2681a7fe0815be7fc9b05f592a551f3a304da611dbca6db8ac92c1f5bfa`
- `en.jsonl`: `955020631266924c31a81691ca29f0f93e7e678e902b6135a9bc134f898f8f18`
- `en_majority.jsonl`: `4886f5cfbe482640b57a691613d277efaeb05494ca0825be15578fb1959ba1a2`
- `es.jsonl`: `8be1e76d5b8e04a988cef92454a62fd6ddac327f26d07dada1cb1d16b7a01a5d`
- `es_majority.jsonl`: `c207924a8b508cbc5ba99866a1309aed399de95dac173b1a5256ab1429e5ff27`
- `fr.jsonl`: `0a92c5364978c6d86ef9e0e721391213dd41256a2bbe92e03dbb22e342b92281`
- `fr_majority.jsonl`: `11c2bf7db8a24bfcc5aca69fc8324f34d409e58b19156261220fd6c9909e06cf`
- `hi.jsonl`: `c11d31f4c2e249d9818d9e194cadfd85897558a1597a86cc9e6674a76f0895ac`
- `hi_majority.jsonl`: `c4dabe1287e0be2b0db880d32828c01d53616c70572088288daa05000677f686`