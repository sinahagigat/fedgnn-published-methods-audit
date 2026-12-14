# E4 literature table and gate 0 (PLAN Section 15)

Search date: 2026-12-07. Step 1 of PLAN Section 16.

## How the search was run

PLAN Section 15 names DBLP as the source. The DBLP API could not be reached from the
work environment (the shell has no route to dblp.org and the web fetch tool is refused
by dblp.org's robots rules), so the venue streams were taken from Crossref instead.
`search_crossref.py` downloads every Crossref record of IEEE TKDE (ISSN 1041-4347),
ACM TKDD (1556-4681) and KAIS (0219-1377) published 2022-2026, and every record of the
ICDM and ICDMW proceedings 2022-2026, matched by their exact Crossref container titles.
`screen.py` applies the five title queries of Section 15 with DBLP's matching rule
(every query word must start a title word). The raw records are in `records.json`, the
query hits in `hits.csv`. This deviation is logged in the PLAN change log.

Counts. Records retrieved: 6,626 (TKDE 2,911; TKDD 788; KAIS 1,293; ICDM 702;
ICDMW 932). ICDM 2026 has no records in Crossref yet, so ICDM is covered for
2022-2025 only. Titles containing "federat": 171 (TKDE 72, ICDM 33, KAIS 28, TKDD 22,
ICDMW 16). Query hits: 22 (20 of them federated). The 151 federated titles that no
query matched were read by hand; two concern graphs and were added to the screening
(FedHGL, rumour-source detection), the other 149 are not about graph data.

KAIS published no paper with a federated graph method in its title in 2022-2026.

Reason codes: task (not node classification), setting (not horizontal subgraph FL),
objective (fairness, attack, architecture search, OOD and so on, not the node
classification estimand of E4), code (no official code), threat (an attack or defence
paper), workshop, preprint.

## Screening of the 22 query hits and the 2 added titles

| Venue, year | Paper (first author) | DOI | Task, setting | Official code | Decision |
|---|---|---|---|---|---|
| ICDM 2022 | GraphFL (Wang) | 10.1109/icdm54844.2022.00060 | node classification; in the official code every client holds the whole graph and only the labelled nodes are split | github.com/binghuiwang/GraphFL, no licence | not comparable (setting); Related Work |
| ICDM 2022 | Temporal KG reasoning via time-distributed representation learning (Liu) | 10.1109/icdm54844.2022.00038 | knowledge graph reasoning, not federated | - | excluded (task, setting) |
| ICDM 2023 | F2GNN, structure-aware group fairness (Cui) | 10.1109/icdm58522.2023.00111 | subgraph FL with a group fairness objective | github.com/nancui0000/F2GNN, no licence | not comparable (objective); Related Work |
| ICDM 2023 | Federated KG completion (Wang) | 10.1109/icdm58522.2023.00175 | link prediction | - | excluded (task) |
| ICDM 2024 | FGLBA backdoor attack (Lu) | 10.1109/icdm59182.2024.00094 | attack on federated graph learning | - | excluded (threat); Related Work on security |
| ICDM 2025 | EC-LDA label distribution inference (Cheng) | 10.1109/icdm65498.2025.00023 | attack on federated graph learning | - | excluded (threat); Related Work on what exchanged quantities reveal |
| ICDM 2025 | Federated graph OOD generalization (Zhu) | 10.1109/icdm65498.2025.00107 | federated graph learning under train/test shift; task to confirm from the full text | not found | partially comparable (code); Related Work, since our temporal split is such a shift |
| ICDM 2025 | FedHGL, hypergraph learning with LDP (added by title) | 10.1109/icdm65498.2025.00149 | federated hypergraph learning | github.com/lbseraph/FedHGL, not checked | not comparable (task); venue now confirmed as ICDM 2025 |
| ICDMW 2023 | Bi-level FGNN for telecom fault detection (Bourgerie) | 10.1109/icdmw60847.2023.10449399 | applied, workshop | - | excluded (workshop) |
| ICDMW 2024 | Fed-LDR (Gao) | 10.1109/icdmw65004.2024.00105 | spatio-temporal forecasting, workshop | - | excluded (workshop, task) |
| TKDD 2023 | FedEgo (Zhang) | 10.1145/3624017 | node classification, horizontal subgraph FL | github.com/FedEgo/FedEgo, no licence | directly comparable, subject to gate 3 (already in E4) |
| TKDD 2024 | FGTL (Mai) | 10.1145/3699962 | unsupervised multi-source transfer to an unlabelled target client | github.com/FedGTL/FGTL, MIT | not comparable (setting) |
| TKDD 2025 | InfoFedGNN (Li) | 10.1145/3737879 | node classification, subgraph FL, information bottleneck | not found | partially comparable (code); code requested |
| TKDD 2026 | GFLValue, fair and robust graph FL via incentives (Pan) | 10.1145/3820373 | incentive mechanism; the conference version (AAAI 2024) uses graph classification datasets | conference code github.com/zjunet/FairGraphFL | not comparable (task, objective) |
| TKDE 2023 | FL-AGNNS, GNN architecture search under FL (Wang) | 10.1109/tkde.2023.3250264 | architecture search | not checked | not comparable (objective) |
| TKDE 2024 | Survey of graph-based anomaly detection in distributed systems (Pazho) | 10.1109/tkde.2023.3282898 | survey | - | Related Work |
| TKDE 2024 | FedEAN (Meng) | 10.1109/tkde.2024.3464516 | federated KG reasoning | - | excluded (task) |
| TKDE 2024 | Is sharing neighbor generator in FGL safe? (Yao) | 10.1109/tkde.2024.3482448 | attack on neighbour generation (FedSage+ type) | - | excluded (threat); Related Work next to the FedGCN and Fed2GNN exchange |
| TKDE 2024 | PrivFusion (Chen) | 10.1109/tkde.2024.3430819 | model fusion by graph matching | - | excluded (setting) |
| TKDE 2024 | Rumour source detection via boosted FL (added by title) | 10.1109/tkde.2024.3390238 | source identification on graphs | github.com/mliwang/FLRSD | not comparable (task) |
| TKDE 2025 | FGNN with hypergraph construction for traffic flow (Wang) | 10.1109/tkde.2025.3607895 | spatio-temporal forecasting | - | excluded (task) |
| TKDE 2026 | MORTIS (Zhang) | 10.1109/tkde.2026.3689321 | federated KG completion | - | excluded (task) |
| TKDE 2026 | TEMPURA (Gao) | 10.1109/tkde.2026.3734471 | fraud detection on temporal cryptocurrency transaction graphs with FL and differential privacy; datasets and client definition not yet read (paywalled) | not found | partially comparable (code); closest work in topic, discussed in detail; code requested |
| TKDE 2026 | Fed2GNN, "Toward Federated Learning of Deep Graph Neural Networks" (Tian) | 10.1109/tkde.2026.3652029 | node classification, horizontal subgraph FL, reconstructs missing cross-client neighbourhoods | github.com/zhihuat/Fed2GNN: no licence, two files named in its README are missing, the paper's link to it not confirmed (the account name matches the first author, Zhihua Tian) | partially comparable until the authors confirm the repository; code requested |

Bibliographic details confirmed from Crossref: Fed2GNN is IEEE TKDE 38(3): 2028-2039,
2026; TEMPURA is IEEE TKDE 38(12): 8515-8527, 2026.

## Gate 0 for candidates from outside the four venues

| Method | Venue | Six questions | Class |
|---|---|---|---|
| FedTAD (Zhu et al.) | IJCAI 2024 | (1) node classification: yes. (2) horizontal subgraph FL: yes. (3) temporal access: class-wise knowledge reliability and local training use training labels only (train_fedtad.py, lines 97-112 and 166-176); the server generator uses no client data. (4) official code: github.com/xkLi-Allen/FedTAD, no licence file, so reimplemented and checked against it. (5) inference: the global model on each client's subgraph, the same as FedAvg with per-client inference. (6) unchanged after adaptation: yes; two classes only change the number of pseudo-label groups. | directly comparable, subject to gates 1 and 2 and the runtime rule; addendum required before step 6 |

Port notes for FedTAD, recorded now so they are not decided later: the official code
caches the reliability matrix on disk under the dataset, partition name and client
count only, so a cached matrix would be reused across seeds whose partitions differ;
the port computes it per run and does not cache it. The generator draws class labels
uniformly (500 synthetic nodes split evenly over classes); this is kept as published,
and the class imbalance of Elliptic and AMLworld is not corrected inside FedTAD.

## Backward snowballing

Reference lists from Crossref of FedEgo (31 references), FedSpray (52), FedGTA (59),
Fed2GNN (54) and TEMPURA (58) were filtered for the four venues. No further federated
graph method was found. Centralised fraud detection papers in TKDE that the references
point to, useful for the Related Work and for citing recent work from these venues:
Spade+ (10.1109/tkde.2024.3394155), H2IDE (10.1109/tkde.2024.3523107),
generative defences of anti-fraud models (10.1109/tkde.2025.3640634) and the survey of
dynamic GNNs (10.1109/tkde.2025.3621291). FedGCN (NeurIPS) and OpenFGL (arXiv) have no
Crossref reference lists; their references were not snowballed.

## Close work outside the venue list (arXiv, title and abstract search)

These are preprints, so none can be a baseline (reason code preprint); all are
Related Work candidates because they address cross-institution AML on graphs:

- Federated layer-wise exchange for cross-client money laundering pattern detection
  (arXiv 2605.06433): AML patterns that cross subgraph boundaries become locally
  unidentifiable, the fragmentation effect E4 studies.
- Pricing cross-bank context in federated AML (arXiv 2610.35996): approximates remote
  account states from transactions both banks record, then tests what further sharing
  is worth.
- FedGraph-VASP (arXiv 2601.17935): exchange of boundary embeddings between virtual
  asset service providers.
- AEGIS, federated mixture of experts for illicit-address screening (arXiv 2611.41303).

## Code requests

Drafts are in `EMAILS.md`: Fed2GNN (repository confirmation and missing files),
TEMPURA, InfoFedGNN, and optionally the ICDM 2025 OOD paper. Deadline from PLAN: code
that arrives before step 6 starts is screened through gate 0 again; later code is noted
in the paper and not run.

## Limits of this search

Crossref coverage of the proceedings may be incomplete (ICDM 2024 has 123 records).
Titles were screened, not abstracts, for the 6,626 records; a federated graph paper
whose title uses neither "federated" nor the query words would be missed. ICDM 2026 is
not yet indexed. The paper calls this a structured venue-specific search, not a
systematic review.
