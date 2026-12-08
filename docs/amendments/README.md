# Recorded amendments

The original plan used a router on multilingual sentence embeddings. Before any test-fold call was made, that router
was replaced in recorded steps. Each document was written at the time of the change and is kept unchanged.

| Document | What it records |
|---|---|
| [`FAJC_ROUTER_V1_AMENDMENT.md`](FAJC_ROUTER_V1_AMENDMENT.md) | Correction of the embedding router's input construction (v0 → v1), after an input-truncation problem was found |
| [`FAJC_ROUTER_V1_2_AMENDMENT.md`](FAJC_ROUTER_V1_2_AMENDMENT.md) | Replacement of the embedding and TF-IDF routers, which failed their development check, by a router on NLI features (v1.2) |
| [`FAJC_ROUTER_V1_2_CALIBRATION_PROTOCOL.md`](FAJC_ROUTER_V1_2_CALIBRATION_PROTOCOL.md) | How the v1.2 router was fitted per fold and its threshold selected on calibration data |

The full list of changes to the original plan is in Appendix D of the paper.
