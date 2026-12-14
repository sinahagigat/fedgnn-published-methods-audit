# FedEgo gate 3, rule 1 (PLAN Section 8)

Rule: every client must hold at least 32 training nodes (one batch of the official
FedEgo loader).

Elliptic. Partitions were rebuilt with e1's own `partition_graph` (Louvain for
protocols A and N, `random_node` for R, 10 clients, repair rule of e1 included) on the
cached graph `data/cache/elliptic_graph_temporal_seed42.pt` (46,564 nodes, 29,894
training nodes, 3,462 training positives), for the evaluation seeds 42-61 and the
tuning seeds 90-92. Per-client counts are in `fedego_gate3_rule1_elliptic.csv`
(460 rows: 2 partition types x 23 seeds x 10 clients).

| Partition | Smallest training set of any client | Median | Largest | Fewest training positives | Clients below 32 |
|---|---|---|---|---|---|
| Louvain (A, N) | 2,000 | 2,945 | 4,051 | 214 | 0 |
| Random (R) | 2,852 | 2,994 | 3,132 | 308 | 0 |

AMLworld NB. The bank partition is fixed; the e2 record of run FedAvg_GCN seed 42
(`e2/results/NB1/artifacts.json`, partition_diagnostics) lists about 153,000 training
nodes per client.

Result: rule 1 passes on both datasets. Rules 2 (temporal and per-client
compatibility, checked during the port) and 3 (runtime) remain, in step 5.
