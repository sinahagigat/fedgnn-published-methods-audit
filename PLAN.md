# E4: published federated graph methods inside the audit

Status: version 8, frozen 2026-12-07 (approved by the author). Later changes only through the change log. No E4 code or run exists yet.
Everything here that can change a result is fixed before the first run. Later changes go
into the change log at the end, with date, reason, and whether they were made before or
after any E4 result was seen.

## 1. Why E4 exists

The earlier comparison relied mostly on our own designs and on one published method
(FED-PUB). The paper's central
claim is that the protocol (partition, fragmentation, budget, stopping rule, inference)
decides which federated design wins. So far that claim rests on FedAvg, FedProx,
FedProto, our selective aggregators and FED-PUB. E4 tests whether it also holds for
published federated graph methods. If a hypothesis below fails, the paper reports that
and narrows the claim.

E4 is not a leaderboard. The method set is closed when step 6 starts (Section 16):
before that, a method can enter only through gate 0 under the rules of Section 13;
after it, no method is added.

## 2. Methods

| Method | Venue | Reference code | Repository licence | Role in E4 |
|---|---|---|---|---|
| FedGTA | PVLDB 17(1), 2023 | github.com/xkLi-Allen/FedGTA | none | published non-uniform, personalised aggregation; H1, H2 |
| FedGCN | NeurIPS 2023 | github.com/yh-yao/FedGCN | MIT | one-time exchange of neighbour aggregates across clients; H3 |
| FedSpray | KDD 2024 | github.com/xbfu/FedSpray | none | class-level structure proxies for minority nodes |
| FedEgo | ACM TKDD 18(2), 2024, doi 10.1145/3624017 | github.com/FedEgo/FedEgo | none | personalised ego-graph learning; conditional on gate 3 |
| FED-PUB | ICML 2023 | ported in e1 | none (ported in e1) | existing personalised baseline |

The licence column refers to the code repositories, not to the papers (the FedGTA paper
is CC BY-NC-ND; that gives no right to copy its code). FedGTA, FedSpray and FedEgo are
therefore reimplemented from the papers, with the official code used only to check
behaviour. FedGCN code may be adapted with attribution. Each module header records the
official commit it was checked against and every deviation.

FedTAD (IJCAI 2024, official code, no licence file) and Fed^2GNN (IEEE TKDE) are not
fixed members of this table; they go through gate 0 (Section 15) like every other
candidate, and enter the experiments only if they pass it. Other screened methods and
the reasons are in the literature table (Section 15).

Names used in the paper: "FedGTA (GCN backbone)" for the primary version and
"FedGTA (official GAMLP backbone)" for the sensitivity run. The GCN-backbone result is
not presented as a reproduction of the FedGTA paper.

## 3. Folder and code constraints

E4 lives in `fedgnn_ext/e4`, a copy of `fedgnn_ext/e1` without its results. New code:
`src/fed/fedgta.py`, `src/fed/fedgcn.py`, `src/fed/fedspray.py`, `src/fed/fedego.py`
(and one file per method admitted by gate 0, Section 13), one
dispatch line per method in `src/train.py::_run_federated`, the algorithm names in
`src/config.py`, configs, `tools/` and `analysis/e4_analysis.py`. e1, e2, the release
folders, both GitHub repositories and both Zenodo records are not touched. E4 has its
own code hash. Thread counts are fixed and recorded: 4 for Elliptic, 6 for AMLworld.

## 4. Protocols, budgets, checkpoints, seeds

Evaluation seeds 42-61, paired across methods. Tuning seeds 90-92 on both datasets,
never used for evaluation. Names follow the paper.

| Protocol | Dataset | Partition | Budget | Stopping |
|---|---|---|---|---|
| A | Elliptic | Louvain, redrawn per seed | budget 1: 100 rounds x 1 step | patience 20, min delta 1e-4 |
| N | Elliptic | Louvain, redrawn per seed | full: 300 rounds x 5 steps | none |
| R | Elliptic | random node partition, redrawn per seed (about 90% of arcs cut) | full | none |
| C0-C24 | Elliptic | fixed Louvain, partition seeds 0-4 and 42-61 | budget 1 | patience 20 |
| Q0-Q9 | Elliptic | fixed Louvain C0-C9 | full | none |
| NB | AMLworld | bank partition (fixed) | full | none |

Protocol B of the paper (random partition, budget 1) is not used in E4. R is the
paper's full-budget random-partition protocol, so H3 compares N, R and NB under the same
budget and the same checkpoint rule, without early stopping mixed into the effect.

Checkpoint rule, as in the paper (Section 3.2, Algorithm S1). Every protocol keeps the
best validation checkpoint over the rounds it runs: federated models with a global
aggregate are selected by the unweighted mean of the clients' validation APs, an
improvement above 1e-4 being required, and the aggregate of that round is tested;
personalised methods are selected as FED-PUB in e1 (mean validation AP of the client
models), each client keeping its own model of the selected round; centralised models
keep any improvement. Full-budget protocols train all 300 rounds and keep the best
validation checkpoint; the checkpoint that patience 20 would have returned is recorded
as well. The last-round model is recorded as an exploratory secondary result. The paper
does not change its checkpoint rule for E4, so old and new results stay comparable.

Seeds and random streams. The partition and the training use separate generators:
Louvain uses the networkx generator seeded with the partition seed, the random partition
its own numpy RandomState, and training the torch generator seeded with the training
seed. For A, N and R the partition seed equals the training seed by design (the
partition is redrawn per seed, as in the paper); for C5-C24 the partition seeds 42-61
coincide numerically with training seeds but feed different generators, so no stream is
shared. This is kept unchanged so that reused FedAvg records stay comparable.

Data handling, splits and scaler are exactly those of the paper. Under protocol A the
Louvain partition cuts 0.17% of arcs (4 to 16 boundary nodes per client of about 4,657),
so FedGCN is expected to equal FedAvg there; R and NB are where cross-client
information can matter.

## 5. Information access

The setting is called "temporal feature and label access, with partitions built from
the topology of all periods". It is not a fully causal setting and the paper says so.

Training access. A training computation may read node features and labels only of
training-period nodes (Elliptic steps 1-34, AMLworld days 1-6). Validation-period nodes
are used only for checkpoint selection and tuning. No component of any method may read
validation- or test-period features or labels while training: not the loss, label
propagation, pseudo-labelling, proxies, moments, neighbour exchange, ego-graph sampling
or Mixup.

Component status in temporal mode, shown in the paper next to the results:

| Method | Component | Status |
|---|---|---|
| FedGTA | label propagation, moments | limited to training-period nodes |
| FedSpray | pseudo-labels on unlabelled nodes | inactive on Elliptic: every training-period node is labelled. Proxy and distillation paths active |
| FedSpray | same | active on AMLworld only if unlabelled training-period nodes exist; checked during the port |
| FedGCN | neighbour aggregates | unaffected: edges only join nodes of the same time step or day |
| FedEgo | ego-graph sampling, Mixup | around training nodes only; confirmed during the port |

The inactive pseudo-label path of FedSpray is a consequence of applying a transductive
method to a temporally split dataset, not an incomplete port, and the paper states it.

Transductive sensitivity. FedGTA and FedSpray also run with the authors' transductive
behaviour on protocol N. This is reported as a reproduction of the official setting and
never ranked against temporal results.

Data path audit, done once and checked against the code: the scaler is fitted on
training nodes only; edges join only nodes of the same time step (Elliptic) or day
(AMLworld); LayerNorm is per node; GCN degrees are therefore within one time step; the
partition uses the topology of all periods and labels of training nodes only (minimum
positives per client). On Elliptic, Louvain communities never cross time steps, so
future topology can only shift the size balancing of clients; on AMLworld the bank
partition is the real ownership of accounts. A partition built from training-period
topology alone is not possible on Elliptic, because test-period nodes have no edges to
training-period nodes and would have no assignment; this is stated as a limitation.

## 6. Gate 1: leakage test

For FedAvg, FED-PUB and each new method in temporal mode: two runs, seed 42, on
protocols N and R (Elliptic) and NB (AMLworld, methods that run there), each shortened
to 20 rounds of 5 steps:

1. normal data;
2. the same data with every validation- and test-period feature replaced by standard
   normal noise, and validation and test labels permuted. Noise and permutation come from
   a separate generator (seed 12345) that does not touch the training generator.

Pass: the parameters of every client model and of the server model are bit-identical
(`torch.equal`) after every round. Checkpoint selection is not compared, since it reads
validation data by design. A failure blocks the method until fixed, and the fix is
logged. The paper presents this as evidence against leakage through training
computations only; leakage before training is covered by the audit in Section 5.

## 7. Gate 2: port fidelity

Every port is checked at two levels, both fixed now. Level 1 (unit) compares
intermediate quantities of the port with the official code on a small deterministic
input: the same graph, the same initial weights loaded into both, one round. Official
code is run only locally for this check and never redistributed. Level 2 (end to end)
runs official code and port on the same data, partition and seeds, 10 runs each, paired
by seed; the port is accepted only if two conditions hold together: the 95% interval of
the mean paired difference in test accuracy (the metric the official code reports) lies
within plus or minus 1.0 percentage point, and the 95% interval of the mean paired
difference in test AP (macro one-vs-rest AP over classes on multi-class datasets) lies
within plus or minus 0.01, the margin used for equivalence in the paper. Requiring the
95% interval inside the margins is a deliberately conservative acceptance rule; it is
stricter than a standard TOST at alpha 0.05, which uses the 90% interval, and the paper
does not call it a TOST. Both come from
the same runs; the official code is modified only locally to write its test scores. Comparison with the numbers in
each paper is reported separately as a sanity check, not as the acceptance criterion.
If an official code cannot be run (dependencies), this is logged and only level 1, with
the official functions extracted and run in isolation, plus the paper comparison remain;
the paper then states it.

FedGCN. In the paper's protocol, before training every client sends the server its
nodes' contributions to the neighbour sums; the server adds them and returns to each
client, once, the aggregated sums it needs for its nodes and, for L = 2, for their 1-hop
neighbours. A client never receives another client's raw node features, but the server
receives every client's contributions. The official code simulates this by giving each
client the L-hop induced subgraph and running GCNConv with normalisation computed on
that subgraph. The port follows the official computation (normalisation on the client's
L-hop induced subgraph). Whether that computation is exactly realisable from the
aggregates of the paper's protocol is a pass/fail check in level 1. Pass: for every
client, the GCN input built only from the quantities the protocol exchanges (the summed
aggregates and the degree counts they carry) matches the official computation within
1e-6. Fail: the method is reported as "FedGCN (official simulation)", H3 is stated for
that version only, and the threat-model table records that clients then use more than
the exchanged aggregates.
In code the neighbourhood is a data transform in front of the unchanged FedAvg client
and server, with no extra random calls. Primary L = 2 (official default); L = 1 is a
variant on R. L = 0 is a sanity test, not a FedGCN configuration: the transform is then
the identity and the run must equal FedAvg bit for bit, inside E4 and against the
released FedAvg records (protocol A, seeds 42-46). Level 1: on a 30-node graph split
over three clients, the L-hop subgraphs, the normalised adjacency entries and the
first-layer pre-activations of port and official code must match to 1e-6. Level 2: Cora
with the official Dirichlet partition. Official-hyperparameter variant (SGD, lr 0.5,
hidden 16, our budget): protocol N, sensitivity.

FedGTA. Primary version uses our GCN encoder; only the procedure around it follows
FedGTA. Level 1: with identical model outputs as input, the label-propagation result,
the smoothing-confidence and neighbour-feature moments of each client, the pairwise
similarities and the personalised aggregation weights must match the official code to
1e-6. Level 2: the official Cora and PubMed Louvain partitions shipped with the
repository. OpenFGL's FedGTA propagates soft predictions of training nodes rather than
their labels and is not the reference. Official GAMLP backbone: protocol N, sensitivity.

FedSpray. Official model and hyperparameters. Level 1: after one round from identical
weights, the reliable-node set, the weighted proxies, the local and global class
proxies, the two distillation losses and the state of `classifier2` must match the
official code to 1e-6. Level 2: the official PubMed partitions. The official client
loads the server `classifier` state into its local `classifier2`; this is compared with
Algorithm 1 of the paper. The official behaviour is the primary version either way;
only a confirmed bug leads to a corrected variant on protocol N, reported as
sensitivity.

FedEgo. After gate 3. Level 1: sampled ego-graph tensors for a fixed sampler seed, the
Mixup outputs (embeddings and averaged labels) and the adaptive mixing weight. Level 2:
one official dataset and Louvain setting.

FED-PUB. Checked on Cora (e1 README).

## 8. Gate 3: FedEgo go/no-go

Checked before porting, from the official code, data statistics and one timing run.
FedEgo enters the experiments only if all three hold; if any fails, it is no-go,
reported with the reason, and kept in Related Work and the literature table. Clients
are never altered to pass.

1. Every client has at least one official training batch (32 training nodes) on
   Elliptic (Louvain and random partitions) and AMLworld. This is the requirement of the
   official data loader; the exact batching code is cited in the module header. Mixup in
   the official code mixes whole batches, not classes, so no per-class minimum is imposed.
2. The method runs in temporal mode with per-client inference without changing its
   definition beyond our splits, partitions and budgets.
3. One protocol N run takes at most 20 minutes with 4 threads (Elliptic); one NB run at
   most 8 hours with 6 threads (AMLworld, decides only the AMLworld runs).

Ego-graph size distribution, share of isolated training nodes and upload size per round
are reported as description and are not reasons to drop the method.

## 9. Tuning protocol T

Same procedure for FedAvg, FED-PUB and the four methods, at most 8 configurations each:

| Method | Grid |
|---|---|
| FedAvg | lr {1e-3 (paper), 1e-2} x loss {class-weighted (paper), unweighted} |
| FED-PUB | lr {1e-2 (official), 1e-3} x loss {unweighted (official), class-weighted} |
| FedGTA | lr {1e-2 (official), 1e-3} x loss {unweighted (official), weighted} x (moment_type, num_moments, gm_alpha) {(origin, 13, 0.65) (official default and PubMed), (hybrid, 6, 0.5) (official Cora)} |
| FedGCN | lr {1e-3, 1e-2} x loss {weighted, unweighted} |
| FedSpray | lr {3e-3 (official), 1e-3} x lambda_1 {1 (official), 5} x loss {unweighted (official), weighted} |
| FedEgo | lr {3e-4 (official), 1e-3} x lamb_c {0.5 (official), 0.25} x loss {unweighted (official), weighted} |

Elliptic: protocol N, seeds 90-92; partitions are redrawn from the run seed and so differ
from evaluation partitions. Criterion: mean over the three seeds of pooled validation AP
at the selected checkpoint under per-client inference. Ties within 1e-4 go to the
official (or, for FedAvg, the paper's) configuration. The choice is frozen for A, N, R,
C and Q.

AMLworld: a restricted learning-rate retuning, not a new hyperparameter search. All
other settings are kept from the Elliptic choice. Each method chooses between the two
learning rates of its own Elliptic grid (FedAvg 1e-3 and 1e-2; FedGTA 1e-2 and 1e-3;
FedGCN 1e-3 and 1e-2; FedSpray 3e-3 and 1e-3; FedEgo 3e-4 and 1e-3), on NB with seeds
90-92, by mean pooled validation AP; ties within 1e-4 go to the Elliptic choice. This
applies to FedAvg and every method that runs on AMLworld. The bank partition is fixed,
so tuning used dedicated seeds and validation data while the bank structure stayed the
same; the paper says exactly this.

Official defaults are also run untouched (Section 13). Tuned and official results are
reported side by side and never mixed.

## 10. Metrics

Primary: pooled test AP under per-client inference (all clients' scores concatenated),
for every method including FedAvg. Per-client inference means that each client scores
its own nodes with its selected model and only the information it has under the method:
its own subgraph, plus the received aggregates for FedGCN.

Global inference, as defined in the paper, means the selected model is applied to the
full graph by a party that sees every node and edge. It exists only for methods with one
global model (FedAvg, FedGCN; for FedGCN the full graph replaces the aggregates). It
changes information access, not only the inference mode, so it is reported in a
separate table and is not used in H3 or H4.

For personalised methods the scores come from separately trained client-specific
models whose score scales may differ across clients; pooled AP can be distorted by
these cross-client scale differences, in either direction. The distribution of
client-level AP is shown next to the pooled value.

Secondary: macro AP over clients with at least k = 10 positive test nodes, always with
the number and share of qualifying clients; k = 5 and 20 are exploratory. Positives and
negatives per client are tabulated.

Precision, recall, F1: one global threshold chosen on pooled validation scores
(`test_metrics_tuned`). Client-specific thresholds are exploratory.

## 11. Statistics

Paired Wilcoxon signed-rank tests over the 20 seeds; Holm correction within each
pre-defined family; paired-t 95% intervals; effects in AP. Equivalence by TOST with
margin 0.01 AP. A non-significant difference is never read as equivalence or as
stability.

Interaction SD (H1, H2): for design d against FedAvg and partition p, let D_p be the mean
over seeds of AP_d minus AP_FedAvg and s_p^2 the seed variance of that difference. The
interaction SD is sqrt(max(0, Var_p(D_p) - mean_p(s_p^2) / 20)), the definition used in
Section 4.4 of the paper (to be checked against the existing analysis code before any E4
analysis is run; if the paper's code differs, the paper's definition is used and this
line is corrected in the change log). Its 95% interval comes from a two-way bootstrap,
2,000 replicates: partitions resampled with replacement, and seeds resampled with
replacement once per replicate and applied to all partitions, since the same 20 seeds
cross all partitions. The same estimator and bootstrap are applied to every design whose
interaction SD is reported.

## 12. Hypotheses (confirmatory)

H1. Under budget 1 on C0-C24, FedGTA minus FedAvg is significantly positive on at least
one partition and significantly negative on at least one (Wilcoxon per partition, Holm
over 25). The interaction SD of FedGTA is reported with its interval next to the
interaction SDs of FedProto and Soft, recomputed from the existing run records with the
same estimator, the same bootstrap and only on the partitions that both designs share
with FedGTA (Soft and FedProto against FedAvg on C0-C24 at budget 1). The values printed
in the paper (FedProto 0.0007; Soft 0.0330 at tau 0.25 and 0.0086 at tau 2, from the
temperature sweep on C0-C9) are not placed next to FedGTA unless the recomputation
shows they were obtained on the same partitions with the same estimator.

Estimand of H1 and H2. Both compare FedGTA in its tuned configuration (Section 9) with
FedAvg in the paper's configuration, because the question is whether a published
method shows the partition dependence measured against the paper's fixed FedAvg runs.
The two arms are therefore not tuned symmetrically, and the paper says so. As a
sensitivity, FedGTA with a GCN backbone and the official PubMed hyperparameters (lr 1e-2,
unweighted loss, origin moments 13, alpha 0.65) is also run on C0-C24 and Q0-Q9 and
reported with the same statistics, labelled exploratory. This is not a reproduction of
the official FedGTA setting, whose default backbone is GAMLP.

H2. The full-training regime reduces partition-dependent heterogeneity relative to the
budget-1 regime. On C0-C9, the interaction SD of FedGTA under the full regime (Q0-Q9:
300 rounds of 5 steps, no early stopping) is smaller than under budget 1 (C0-C9:
100 rounds of 1 step, patience 20): the bootstrap 95% interval of the difference (full
minus budget 1) lies below zero, with the same resampling on both. The two regimes
differ in rounds, local steps and stopping rule at once, so H2 concerns the regime and
not the effect of budget alone. Per-partition differences with intervals and sign
consistency across Q0-Q9 are description, not a test.

H3. On R and NB, FedGCN-2hop minus FedAvg under per-client inference is positive
(Wilcoxon, Holm over the two settings). On A, FedGCN-2hop and FedAvg are equivalent
within 0.01 AP (TOST). Three differences are always reported with intervals: centralised
minus FedAvg, FedGCN minus FedAvg, centralised minus FedGCN. The gap closure
(FedGCN - FedAvg) / (centralised - FedAvg) is reported only if the lower 95% bound of
centralised minus FedAvg is above zero; otherwise it is reported as undefined.
Centralised references are the full-budget centralised GCN (Elliptic, 1,500 steps, best
validation checkpoint, the same model for N and R because it does not depend on the
partition) and NC (AMLworld).

H4. Rankings depend on protocol. Methods: FedAvg, FED-PUB, FedGTA, FedGCN, FedSpray and,
if gate 3 passes, FedEgo; protocols A, N and R; per-client inference; tuned
configurations. The family is every method pair in every protocol, with one Holm
correction over the whole family: with FedEgo, 6 methods give 15 pairs and
15 x 3 = 45 tests; without FedEgo, 5 methods give 10 pairs and 10 x 3 = 30 tests. A
method admitted by gate 0 before step 6 joins the family. In general, with M_p the set
of H4 methods pre-registered to receive 20 evaluation runs in protocol p, the family has
sum over p in {A, N, R} of |M_p|(|M_p| - 1)/2 tests; the sets M_p and the count are
written in the change log before step 6 and are not changed after any E4 result. A
method that fails a gate or a runtime rule after that point is reported as missing and
its tests stay in the Holm denominator with p = 1, so the step-down procedure is
applied to the full fixed family; p = 1 is a placeholder for the correction, not a test
result, and the paper lists such tests as not run. H4 holds if some pair is significant in one
direction in one protocol and in the other direction in another. Because pooled AP
can be distorted by client score scales (Section 10), each significant reversal is also
looked at with macro AP (k = 10) on the same runs, descriptively and without a further
test: it is labelled directionally corroborated if the mean macro AP differences have
the same signs as the pooled reversal in both protocols, and metric-dependent
otherwise. The paper reports both labels and does not call a reversal robust on this
basis. Exploratory companion: Kendall's tau-b between the rankings
by mean pooled AP of each pair of protocols, with a 95% interval from 2,000 bootstrap
replicates of the 20 seeds (same seeds for all methods within a replicate). Methods
missing from a protocol are never ranked in it.

Everything else in E4 is labelled exploratory.

## 13. Run matrix

Status per cell: run in E4, reuse an earlier record after an identity check, or not run
with the reason. Identity check: the listed number of reused runs are rerun in E4 and
must be bit-identical to the earlier records (same code path, same thread count); if not,
the whole cell is rerun in E4.

Elliptic

| Method | A | N | R | C0-C24 | Q0-Q9 | Sensitivities (N) |
|---|---|---|---|---|---|---|
| FedAvg, paper config | run | run | run | reuse, check 5 | reuse, check 5 | - |
| FedAvg, tuned (only if T picks another config) | run | run | run | not run: H1/H2 compare against the paper config | not run, same reason | - |
| Centralised GCN, budget 1 and full | reuse, check 5 | reuse, check 5 | same as N | - | - | - |
| FED-PUB official | reuse PA, check 5 | reuse PN, check 5 | run | not run: not in H1/H2 | not run | - |
| FED-PUB tuned (only if T picks another config) | run | run | run | - | - | - |
| FedGTA official | run | run | - | - | - | GAMLP backbone; transductive |
| FedGTA, GCN backbone, official PubMed hyperparameters | - | - | - | run (H1 sensitivity) | run (H2 sensitivity) | - |
| FedGTA tuned | run | run | run | run (H1) | run (H2) | - |
| FedGCN tuned, L = 2 | run | run | run | - | - | official hyperparameters |
| FedGCN L = 1 | - | - | run | - | - | - |
| FedGCN L = 0 (sanity) | seeds 42-46 | - | - | - | - | - |
| FedSpray official | run | run | - | - | - | transductive; corrected (only if bug confirmed) |
| FedSpray tuned | run | run | run | not run: H1/H2 concern FedGTA | not run | - |
| FedEgo official (gate 3) | run | run | - | - | - | - |
| FedEgo tuned (gate 3) | run | run | run | not run | not run | - |

FedAvg on H1/H2 stays the paper configuration, so FedGTA is compared with exactly the
FedAvg runs of the paper's C and Q protocols.

AMLworld (NB, bank partition)

| Method | Status |
|---|---|
| FedAvg | reuse e2 NB, check 2 seeds; rerun all 20 only if the lr mini-grid picks another lr |
| Centralised (NC) | reuse e2 NC, check 1 seed |
| FedGTA, FedGCN (L = 2) | run, 20 seeds |
| FedSpray | run if its smoke run meets 8 h per NB run |
| FedEgo | run if gate 3 passes for AMLworld |
| FED-PUB | not run: it was not part of the AMLworld study and is not in H3 |

Run counts (approximate)

| Block | Runs |
|---|---|
| Gate 1, leakage (short runs, 2 per method and protocol) | Elliptic 6 methods x 2 protocols x 2 = 24; AMLworld 2 x (FedAvg + 2 to 4 methods) = 6 to 10 |
| Identity checks, Elliptic | FedAvg C 5 + FedAvg Q 5 + centralised budget 1 5 + centralised full 5 + FED-PUB PA 5 + FED-PUB PN 5 + FedGCN L = 0 5 = 35 |
| Identity checks, AMLworld | FedAvg NB 2 + NC 1 = 3 |
| Free identity comparison | the 60 E4 FedAvg runs on A, N, R are compared with the paper's records for the same seeds; no extra runs |
| Tuning T, Elliptic | up to 108 |
| Official defaults, Elliptic | up to 140 |
| FedAvg rerun A, N, R | 60 |
| Tuned, Elliptic (4 methods x A, N, R, FedGCN L = 1 on R) | up to 260 |
| Conditional tuned FedAvg and FED-PUB | up to 120 |
| H1 (FedGTA x C0-C24) | 500 |
| H2 (FedGTA x Q0-Q9) | 200 |
| Sensitivities, protocol N | 80 to 100 |
| H1/H2 sensitivity (FedGTA, GCN backbone, PubMed hyperparameters x C0-C24 and Q0-Q9) | 700 (about 25 to 45 run-hours) |
| AMLworld smoke (20 rounds) | up to 4 |
| AMLworld lr retuning | 2 lr x 3 seeds x (FedAvg + 2 to 4 methods) = 18 to 30 |
| AMLworld NB | FedGTA 20 + FedGCN 20 = 40; + FedSpray 20 and FedEgo 20 if they pass; + FedAvg 20 if its lr changes; 40 to 100 |

Compute, from earlier logs (FED-PUB: about 20 s per budget-1 run and 6 min per full run
with 4 threads; AMLworld FedAvg NB about 2.5 h per run, FedProto and Soft about 5 h,
with 6 threads). A "run-hour" below is one run with its fixed thread count for one hour.

Elliptic: about 125 to 195 run-hours, including the H1/H2 sensitivity (500 budget-1
runs at 20 to 40 s and 200 full runs at 6 to 12 min), 2 to 3 days of wall time with 4
workers.

AMLworld, assumed per NB run (to be replaced by smoke-run measurements): FedAvg 2.5 h,
FedGTA 2.5 to 5 h, FedGCN L = 2 5 to 8 h, FedSpray 5 h, FedEgo up to 8 h (gate 3).

| AMLworld block | Run-hours |
|---|---|
| NB, FedGTA and FedGCN | 150 to 260 |
| NB, FedSpray (conditional) | 100 |
| NB, FedEgo (conditional) | up to 160 |
| NB, FedAvg rerun (only if its lr changes) | 50 |
| lr retuning (18 to 30 full runs) | 70 to 150 |
| identity checks, leakage, smoke | about 20 |
| Total | 240 (minimum) to 740 (everything conditional runs) |

With 3 workers of 6 threads this is about 3.5 to 10 days of wall time. The lower end
holds if FedSpray and FedEgo do not run on AMLworld and FedAvg keeps its lr. All figures
are revised after the smoke runs and the revision is logged.

Methods admitted by gate 0. A method that passes gate 0 before step 6 (for example
FedTAD, or Fed^2GNN once its code is confirmed) is run under the rules already fixed for
the four main methods, with nothing chosen after seeing E4 results:
- code: a new file `src/fed/<method>.py`, dispatched like FED-PUB; `src/` of e1 and
  `main.py` untouched;
- gates: gate 1 exactly as in Section 6; gate 2 with the same two levels and the same
  acceptance limits as Section 7 (1e-6 for unit checks, 95% interval within plus or
  minus 1.0 percentage point in accuracy and within plus or minus 0.01 in AP over 10
  paired runs);
- runtime: at most 20 minutes per protocol-N run on Elliptic (the FedEgo rule); on
  AMLworld only if its smoke run meets 8 hours per NB run (the FedSpray rule);
- tuning: protocol T of Section 9, at most 8 configurations, seeds 90-92, selection by
  mean pooled validation AP; AMLworld lr retuning as in Section 9;
- runs: official configuration on A and N, tuned configuration on A, N and R, 20
  evaluation seeds 42-61, same checkpoint rule, per-client inference for H4; global
  inference reported in the separate table; not run on C0-C24 or Q0-Q9 (H1 and H2
  concern FedGTA); on AMLworld NB with 20 seeds if the runtime rule holds;
- hypotheses: H4 only, under the family rule of Section 12; H3 only if the method
  exchanges neighbourhood information across clients, as FedGCN does, and then as a
  separate exploratory comparison, not added to the confirmatory H3;
- exchange: a row in the Section 14 table, filled from the paper and code before step 6.
Per admitted method this adds up to 24 tuning runs, 40 official runs and 60 tuned runs
on Elliptic, 6 gate 1 runs and 10 gate 2 runs, and on AMLworld up to 6 lr runs and 20 NB
runs (up to about 210 run-hours at 8 hours per run). A short addendum per admitted method
records only what the rules above leave method-specific: its grid of at most 8
configurations; its level-1 unit checks; for level 2, the official reference dataset,
partition and split, the 10 paired seeds, the inference mode and checkpoint rule of the
official code, and the two metrics above; its Section 14 row; its measured runtime. It is
added to this file and the change log before step 6. If the added AMLworld cost would
push the total beyond 1,000 run-hours, the admitted method runs on Elliptic only and the
paper says so.

## 14. What is exchanged, by whom, and what it may reveal

Each cell is checked against the code during the port and cited by file and line in the
supplement. Derived does not mean safe.

| Method | Weights | Extra information | Granularity | Raw or derived | Uses labels | Frequency | Direction | What it may reveal |
|---|---|---|---|---|---|---|---|---|
| FedAvg, FedProx | yes | none | - | - | no | every round | client to server, server to client | what model updates reveal |
| FedProto (ours) | yes | class prototypes | class | derived | yes | every round | both | class-conditional feature summaries |
| FED-PUB | yes | model outputs on a public random graph | model | derived | no | every round | client to server | model behaviour |
| FedGTA | yes | label-propagation moments, mixed neighbour-feature moments | client | derived | yes | every round | client to server | client label and topology statistics |
| FedSpray | yes | class proxies; training label distribution | class; client | derived | yes | proxies every round, label counts once | client to server; global proxies back | class distribution and class summaries |
| FedGCN | yes | neighbour-feature sums | node | derived: linear aggregates of raw node features | no | once, before training | each client sends its contributions to the server; the server returns the summed aggregates to the clients | the server sees every client's contributions; a sum over few neighbours can reveal the raw features of a low-degree boundary node to the receiving client. As run (official simulation; gate 2 level 1, part 2 failed): each client holds the raw features and the induced edges of every node within L hops of its own nodes, which is more than the protocol's aggregates |
| FedEgo | yes | Mixup-averaged ego-graph embeddings with averaged one-hot labels | batch of nodes | derived | yes | every round | client to server | batch-level representations and label mix |

Results of methods that send node- or batch-level information carry that caveat: a gain
may come from what the server or the clients receive, not only from the algorithm.

## 15. Literature search (structured, venue-specific)

Venues: IEEE TKDE, ACM TKDD, KAIS, IEEE ICDM, 2022-2026, final published versions; a
preprint or workshop version of a paper is recorded separately. Source: DBLP venue
streams. Title queries: "federated graph", "federated graph neural", "subgraph
federated", "federated node classification", "distributed graph learning". For each
hit: task (node, link, graph), setting (horizontal subgraph, vertical, transfer,
recommendation, other), official code yes or no, and decision: baseline, related work,
or excluded with a reason code (task, setting, no code, threat model, workshop or
preprint). Counts at each step are kept. Backward snowballing: the reference lists of
FedEgo, FedGTA, FedSpray, FedGCN and OpenFGL, restricted to the same venues and years.
The search date is recorded. If screening shows more relevant papers than expected, it
is completed even if it takes longer than one day. In the paper it is called a
structured venue-specific search, not a systematic review. Federated fraud and AML work
outside the four venues that is close to this study (for example on temporal
transaction graphs) is screened in the same table, marked as outside the venue list.

Gate 0, eligibility. Every candidate found above is checked against six questions:
(1) is the task node classification; (2) is the method designed for horizontal subgraph
federated learning; (3) can it run under our partitions and the temporal access rule of
Section 5 without changing its definition; (4) is official code available, so that
gate 2 is possible; (5) is its inference compatible with per-client inference;
(6) does the algorithm stay the same after the adaptations needed to run it. The outcome
is one of three classes. Directly comparable (all six yes): enters the experiments,
subject to gates 1 and 2; adding a method here is logged in the change log as a decision
taken before any E4 result. Partially comparable (task and setting match but 3, 4, 5 or
6 fails): discussed in the paper next to the results, with the failing condition named,
and not run. Not comparable: Related Work, with the reason.

A method without official code cannot pass gate 2 and is not reimplemented from the
paper alone, because the port could not be verified. For the methods below the authors
are asked for code by e-mail at the start of step 1; code received before step 6 starts
is screened through gate 0 again, code received later is noted in the paper and not run.
A public repository counts as official code only if the paper links to it or the authors
confirm it; until then the method is at most partially comparable. Official code without
a licence is not copied: the method is reimplemented from the paper and the code is used
only to check behaviour, as for FedSpray and FedEgo.

Candidates known before the search (to be confirmed in the table):

| Method | Venue | Task and setting | Official code found | Provisional class |
|---|---|---|---|---|
| Fed^2GNN (Tian et al.) | IEEE TKDE (2026, issue to confirm; DOI 10.1109/TKDE.2026.3652029, to verify in step 1) | node classification, horizontal subgraph FL, reconstructs missing neighbourhoods with ego-trees | repository github.com/zhihuat/Fed2GNN (no licence; README names files missing from it; link to the paper not confirmed) | partially comparable until the authors confirm the code; then screened again |
| FedTAD (Zhu et al.) | IJCAI 2024 | node classification, horizontal subgraph FL, topology-aware data-free distillation on the server | official, github.com/xkLi-Allen/FedTAD (no licence file) | to classify; inference is the global model on each client's subgraph |
| TEMPURA (Gao et al.) | IEEE TKDE 38(12): 8515-8527, 2026, doi 10.1109/TKDE.2026.3734471 | federated fraud detection on cryptocurrency transaction graphs with temporal learning and differential privacy; datasets and client definition to confirm | not found | to classify after reading; closest work in topic, discussed in the paper whatever its class |
| FedEgo | ACM TKDD 18(2), 2024 | node classification, horizontal subgraph FL | yes | directly comparable, subject to gate 3 |
| GraphFL | IEEE ICDM 2022 | semi-supervised node classification, meta-learning | yes | to classify |
| InfoFedGNN | ACM TKDD 19(6), 2025 | subgraph FL | not found | to classify |
| FGTL | ACM TKDD 19(1) | graph transfer learning to a target client | to check | not comparable (setting) unless the table shows otherwise |
| F2GNN | IEEE ICDM 2023 | group fairness in federated GNNs | yes | not comparable (objective) unless the table shows otherwise |
| FedHGL | venue to confirm (arXiv 2408.05160) | federated hypergraph learning | to check | not comparable (hypergraph task) |
| LG-VGAE | KAIS 67, 2025 | centralised detection on Elliptic | not found | not comparable (not federated); Related Work |

## 16. Order of work

1. Literature table and gate 0 (Section 15), including the code requests; FedEgo gate 3
   rule 1 from data and code, in parallel.
2. FedGCN, L = 0 sanity test, gate 1.
3. FedGTA, gate 2, gate 1.
4. FedSpray, gate 2 with Algorithm 1, gate 1.
5. FedEgo gate 3 rules 2 and 3; if go, port, gate 2, gate 1.
5a. Methods admitted by gate 0, if any: addendum (Section 13), port, gate 2, gate 1;
    the H4 sets M_p and test count written in the change log.
6. Identity checks, tuning T, then the Elliptic runs of Section 13.
7. AMLworld smoke runs, lr mini-grid, NB runs.
8. `analysis/e4_analysis.py`, supplement tables, then the manuscript sentence by
   sentence with approval.

No method enters full runs before passing gates 1 and 2.

## 17. Change log

| Date | Change | Reason | Before or after E4 results |
|---|---|---|---|
| 2026-12-07 | Version 1 written | - | before |
| 2026-12-07 | Version 2: protocol B replaced by R; checkpoint rule stated; full method x protocol matrix with reuse and identity checks; H2 restated as an interaction-SD comparison; H4 family and Holm over all pairs and protocols; gap-closure rule; interaction SD and bootstrap defined; FedGCN exchange stated exactly, L = 0 called a sanity test; FedEgo gate rule 1 tied to the official loader; information-access naming; threat-model columns; leakage test extended to validation labels and to N, R, NB; licence column clarified; section reference fixed | revision of version 1 and a check against the manuscript (protocol B is budget 1 in the paper) | before |
| 2026-12-07 | Version 3: H4 test count corrected (30 without FedEgo, not 36); H2 stated as a regime comparison; two-level fidelity checks (unit-level intermediates, then paired end-to-end runs with a 1.0-point equivalence margin; paper numbers as sanity check only); FedGCN normalisation corrected to follow the official code (subgraph-local, not global degrees); AMLworld retuning made method-specific within each method's own Elliptic lr pair, 3 seeds; per-client and global inference defined, global kept out of H3 and H4; "separately calibrated" wording fixed; interaction SDs of FedProto and Soft recomputed with the same estimator on shared partitions; random streams of partition and training documented; identity checks counted by formula; AMLworld counts and run-hours itemised, including a possible FedAvg rerun; FedGCN threat-model row corrected | revision of version 2 and a check of the official FedGCN code | before |
| 2026-12-07 | Version 4: gate 0 (eligibility with six questions and three classes) added to Section 15; rule that methods without official code are not reimplemented from the paper, with code requests to the authors and a deadline (start of step 6); candidate table with Fed^2GNN and TEMPURA (both IEEE TKDE 2026) and FedHGL; screening extended to close federated fraud work outside the four venues | literature check pointing to TEMPURA, Fed^2GNN and FedHGL; Fed^2GNN and TEMPURA confirmed as TKDE papers by search, no official code found for either | before |
| 2026-12-07 | Version 5: FedTAD moved from a fixed exclusion to gate 0; Fed^2GNN row updated with the public repository and a provenance rule (official only if linked by the paper or confirmed by the authors); unlicensed official code is reimplemented, not copied; tuning seeds 90-92 on both datasets (Section 4 said 90-91 for AMLworld); pass/fail rule for FedGCN's aggregate-only realisability; H4 family size for methods admitted by gate 0 and robust versus metric-dependent reversals by macro AP. No further method is added after this version except through gate 0 before step 6 | revision of version 4; both repositories cloned and inspected | before |
| 2026-12-07 | Version 6: rules for methods admitted by gate 0 (code, gates 1 and 2, runtime limits, tuning, runs, hypotheses, exchange row, cost per method, cap of 1,000 run-hours above which an admitted method runs on Elliptic only), with a short method-specific addendum before step 6 and a step 5a; H4 family size counted per protocol from the sets M_p, fixed in the change log before step 6, with methods lost after that point kept in the Holm denominator; macro AP check renamed from robust to directionally corroborated (descriptive, no further test); Fed^2GNN DOI noted as unverified; consistency pass over Sections 3, 12, 13 and 16 | revision of version 5 | before |
| 2026-12-07 | Version 7: method set closed at the start of step 6 (Section 1 brought in line with Section 13); gate 2 level 2 requires both accuracy within 1.0 percentage point and AP within 0.01 on the same runs; tests lost after the H4 family is fixed enter Holm with p = 1; estimand of H1 and H2 stated (tuned FedGTA against the paper's FedAvg), with FedGTA official defaults on C0-C24 and Q0-Q9 as an exploratory sensitivity (700 Elliptic runs). Intended as the last version before freezing | revision of version 6 | before |
| 2026-12-07 | Version 8: H1/H2 sensitivity renamed (GCN backbone with FedGTA's official PubMed hyperparameters; not the official GAMLP setting); its cost added to the Elliptic estimate (now 125 to 195 run-hours); level-2 items of the per-method addendum listed; M_p defined as methods pre-registered for 20 runs; p = 1 stated as a placeholder; the 95% acceptance interval of gate 2 described as conservative and not as a TOST. Last version before freezing | revision of version 7 | before |
| 2026-12-07 | Version 8 approved and frozen; step 1 started | author approval | before |
| 2026-12-07 | Step 1 results (no change to the design): (a) deviation from Section 15, the venue streams were taken from Crossref because the DBLP API could not be reached from the work environment; same venues, years and title queries, DBLP's word-prefix matching; method and counts in `lit/LIT_TABLE.md`. (b) Gate 0: FedTAD (IJCAI 2024) classed directly comparable, so it enters under the Section 13 rules and needs its addendum before step 6; Fed2GNN (TKDE 38(3), 2026, doi 10.1109/tkde.2026.3652029), TEMPURA (TKDE 38(12), 2026) and InfoFedGNN (TKDD 2025) partially comparable for lack of confirmed code, authors asked; FedHGL confirmed as ICDM 2025 and not comparable (hypergraph). (c) KAIS has no federated graph paper in 2022-2026 by title. (d) FedEgo gate 3 rule 1 result in `lit/fedego_gate3_rule1.md` | search of 2026-12-07 | before |
| 2026-12-07 | Editorial: Section 9 now points to Section 13 (run matrix) for the official-default runs; it pointed to Section 12 by mistake. No change to the design | check of version 8 | before |
| 2026-12-07 | Step 2, FedGCN (rule applied, no design change): gate 2 level 1, part 1 passed (port and official get_in_comm_indexes give the same node sets, edges, training nodes, normalised adjacency and first-layer outputs for L = 0, 1, 2; differences 0); part 2 failed (the official subgraph-local normalisation differs from the protocol's full-graph normalisation at 0.20% of own nodes on the Elliptic A/N partition and 46.86% on the R partition, seed 42). By the Section 7 rule the method is reported as "FedGCN (official simulation)", H3 refers to that version, and the Section 14 row now says what clients hold. Gate 1 tool has a positive control (noise on training-period nodes must change the trajectory) | `checks/fedgcn_level1.txt`, cloud run of `tools/fedgcn_level1_check.py` | before |
| 2026-12-07 | Step 2 closed on the author's machine (Python 3.14.6, torch 2.14.1+cpu): FedGCN with L = 0 reproduces the released FedAvg records of protocol A, seeds 42-46, bit for bit (scores, metrics, best round, rounds run; the early-stopping outputs written only by the newer code are listed, not compared); gate 1 passed for FedAvg and FedGCN on N and R, and the control run detected the change from round 1. Comments in the E4 code shortened afterwards, behaviour rechecked (L = 0 against FedAvg and level 1 unchanged) | `checks/fedgcn_L0_vs_release_A.txt`, `checks/gate1_*.json` | before |
| 2026-12-07 | Step 3, FedGTA (rules applied, no design change): gate 2 level 1 passed against the official code at commit f8f6828 (payload, acceptance and weights, largest difference 3e-7, including a forced-rejection case); level 2 passed on the shipped 10-client Louvain splits, 10 paired seeds, port minus official: Cora accuracy +0.0002 [-0.0081, +0.0085], AP -0.0010 [-0.0073, +0.0053]; PubMed accuracy +0.0002 [-0.0016, +0.0019], AP -0.0000 [-0.0006, +0.0006]. Gate 1 passed on N and R, control detected from round 1. With aggregation forced to FedAvg the E4 code reproduces the released FedAvg records of protocol A, seeds 42-46, bit for bit. Observation for the paper: under the temporal access rule every training-period node is labelled, so label propagation returns the labels, the moments reduce to class statistics and the confidence to an edge-count term; on Elliptic A, seed 42, every client accepts all ten others and FedGTA acts as FedAvg weighted by edge count. The transductive sensitivity stays as pre-registered | `checks/fedgta_level1.txt`, `checks/fedgta_level2_*.txt`, `checks/gate1_FedGTA_GCN_*.json`, `checks/fedgta_asfedavg_vs_release_A.txt` | before |
| 2026-12-07 | Step 4, FedSpray (rules applied, no design change): official code github.com/xbfu/FedSpray, commit 7e3d589, no licence, reimplemented in `src/fed/fedspray.py`. Gate 2 level 1 passed on the official PubMed partitions (3 clients, one round from identical weights): reliable nodes, weighted proxies, local and global class proxies, both distillation losses, classifier2 and all weights equal, largest difference 0, on torch 2.15 and 2.14.1. Level 2 passed: official partitions, 500 rounds, 10 paired seeds, port and official give identical accuracy and macro AP on every seed (mean accuracy 0.8755, AP 0.9221, difference 0). Gate 1 passed on N and R, control detected from round 1. Comparison with Algorithm 1: the global proxies in the official server are weighted by the clients' class fractions, which is Eq. 15 of the paper. The official client starts its local projector (classifier2) from the global classifier; Algorithm 1 passes the whole global encoder to the client and does not name the source of the projector, so this is a suspected, not a confirmed, deviation and only the official behaviour is run. Level 2 covers the published transductive path only; the temporal path (no unlabelled nodes) is covered by gate 1 and by level 1 of the shared code | `checks/fedspray_level1.txt`, `checks/fedspray_level2_PubMed.txt`, `checks/gate1_FedSpray_*.json` | before |
| 2026-12-07 | Deviation (scope, decided by the author for time): the tuning step of Section 13 is dropped. Every method runs once with its official settings on the GCN or official backbone; the paper states this. Main Elliptic runs use protocols N (Louvain) and R (random node split), 300 rounds x 5 local epochs, no early stopping, seeds 42-61, configs `e4_N_main.yaml` and `e4_R_main.yaml`, launcher `tools/run_e4_main.ps1`. FedAvg_GCN is rerun inside E4 for pairing | `configs/e4_*_main.yaml`, `tools/run_e4_main.ps1` | before |
| 2026-12-08 | Results, Elliptic, 20 seeds, test AP from per-client inference (the only inference FedGTA and FedSpray have), paired against FedAvg, Wilcoxon with Holm over three methods per protocol. N: FedAvg 0.579; FedGCN +0.002 [-0.003, +0.007], p_Holm 0.43; FedGTA -0.002 [-0.005, +0.001], p_Holm 0.31; FedSpray 0.166, -0.413, p < 0.001. R: FedAvg 0.530; FedGCN 0.582, +0.052 [+0.035, +0.069], 18/20 seeds, p_Holm < 0.001; FedGTA +0.001 [-0.007, +0.008], p_Holm 0.93; FedSpray 0.190, -0.341, p < 0.001. FedGCN on R took about 5 times the run time of FedAvg (1552 s against 304 s per seed) | `results/N_*`, `results/R_*` | after |
| 2026-12-08 | Sensitivity added after the main FedSpray result (not pre-registered): tag `fedspray_pyg_init` keeps the PyG default initialisation of SAGE instead of the official uniform [0, 1) one; the official path is unchanged and level 1 still gives a difference of 0. Reason: with the official init the validation AP on Elliptic was still rising at round 300 (0.45 against 0.83 for FedAvg). Result, 20 seeds: N 0.368, -0.212 [-0.236, -0.187]; R 0.348, -0.182 [-0.208, -0.156]; no seed above FedAvg. With the default init the validation AP peaks near round 15 (N) and round 8 (R) and then falls, so the gap is not explained by the initialisation alone | `results/*_FedSpray_PyGInit` | after |
| 2026-12-11 | AMLworld, protocol NB (bank partition, 11.7 % of edges kept inside clients), 300 rounds, seeds 42-46 (deviation: 5 seeds instead of 20 because of run time). FedAvg_GCN is not rerun: e2 ran it with the same code (`e2/results/NB1`). Test AP, paired against FedAvg per-client AP 0.215 (global-model AP 0.252): FedGCN 0.336, +0.122 [+0.112, +0.133], paired t p = 5e-6, 5/5 seeds, also +0.085 above the FedAvg global model on 5/5 seeds; FedGTA 0.213, -0.002 [-0.010, +0.005]; FedSpray 0.069, -0.146 [-0.156, -0.137]; FedSpray with PyG init 0.194, -0.021 [-0.030, -0.013]. FedGCN took 10-14 h per seed at 8 threads against about 2.5 h for FedAvg at 6 threads; each client received about 0.9 M nodes. Seeds 45-46 of FedGCN ran in `results/NB_FedGCN_L2_GCN_b`; two runs were cut by Windows restarts and resumed from the last finished seed | `configs/e4_NB_main.yaml`, `results/NB_*` | after |
| 2026-12-12 | Method set closed (deviation from Section 16, decided by the author). FedEgo is dropped without a port. Fed2GNN (TKDE 2026) is not run: the paper links github.com/zhihuat/Fed2GNN, but at commit c8d5968 the code does not import (`FeatureSeparation.data_generate` is missing, `src.decoder` does not exist at that path, `src.utils.weight` does not exist, and `main_fed2gnn_gcn.py` named in the README is absent), and `train_gnn` selects the best round on test loss and accuracy. The paper names FedGCN as the accuracy target of Fed2GNN and reports accuracy comparable to it; its stated gain is communication for deep GNNs. FedGCN is run here. TEMPURA (TKDE 2026) is cited, not run: the paper links an anonymous repository; the archive (9 files) has no licence and no data, the model needs per-transaction timestamps, and the paper states that cross-organisation edges are never reconstructed, so by design it sits with FedAvg on the question studied here. InfoFedGNN (TKDD 2025) is cited, not run: the paper links no code and its conclusion limits it to static subgraphs. No code-request e-mails were sent. FedTAD stays optional | `lit/` | after |
| 2026-12-12 | FedSage+ (Zhang et al., NeurIPS 2021) added as `FedSagePlus` (deviation from Section 16, decided by the author after a check of the literature noted that the best-known missing-neighbour method was absent). The official repository (github.com/zkhku/fedsage, commit 5b3429a) has no licence and needs TensorFlow 2.4 and StellarGraph, so the method is reimplemented from OpenFGL (github.com/xkLi-Allen/OpenFGL, commit 5483768, MIT; licence in `third_party/`). Level 1 is therefore run against OpenFGL, not against the official code: on Cora over three clients in OpenFGL's transductive setting the impaired graphs, masks and missing-neighbour targets match exactly, and per-epoch NeighGen and classifier losses and gradients match within 2.1e-6 (tolerance 1e-5). Settings are the OpenFGL defaults (10 generator rounds, hidden portion 0.5, at most 5 generated neighbours, SAGE with 64 hidden units, lr 0.01); rounds and local epochs follow the protocol. Temporal adaptation: hidden nodes and the cross-client neighbour targets come from training nodes only, and during training only training nodes receive generated neighbours; later nodes receive theirs at inference, drawn outside the training random stream. The first gate 1 run failed at round 1 because the number of generated neighbours of validation and test nodes moved the dropout draws; after the change gate 1 passes on N (20 rounds, all weights identical) and the control fails as expected. A run saves its state after every round and resumes from it; a run killed three times (in both phases, once during a file write) gave predictions identical to an uninterrupted run. AMLworld is not run yet: building the cross-client targets in Python is too slow for about 150k training nodes per client | `src/fed/fedsageplus.py`, `tools/fedsageplus_level1_check.py`, `checks/fedsageplus_level1.txt`, `checks/gate1_FedSagePlus_N_seed42*.json` | before |
| 2026-12-12 | FedSage+ results on Elliptic (20 seeds, 300 rounds, per-client test AP, paired against FedAvg, Holm within protocol). N: 0.454 against 0.579, difference -0.125 [-0.148, -0.103], 0 of 20 seeds above, p_Holm < 0.001. R: 0.526 against 0.530, difference -0.004 [-0.023, +0.015], 7 of 20 seeds above, p_Holm 0.90. FedSage+ therefore loses clearly when almost no edges are cut and only draws level with FedAvg when about 90% are cut, while FedGCN gains +0.052 on R. Mean best validation AP was 0.806 (N) and 0.834 (R) against 0.836 and 0.842 for FedAvg, so the loss on N appears on the test period, not in model selection. FedSage+ keeps the OpenFGL classifier (GraphSAGE) and its settings, so part of the gap may come from the architecture rather than from neighbour generation; this is stated with the results. Gate 1 on R also passed on the author's machine (20 rounds, all weights identical; control differs from round 1). During the gate a Windows restart left an unreadable checkpoint; checkpoints are now synced to disk before they replace the old file, an unreadable checkpoint restarts the seed with a warning, and gate 1 runs without checkpoints. None of the 40 main runs resumed. AMLworld is not run for FedSage+ (see the row above) | `results/N_FedSagePlus`, `results/R_FedSagePlus`, `analysis/` | after |
| 2026-12-13 | Not run, recorded late: protocols A, C0-C24 and Q0-Q9 for the published methods, and so H1, H2 and H4; FED-PUB on R and its PN identity check; gate 1 on NB; the H3 equivalence check is made on N instead of A; with 5 NB seeds the exact Wilcoxon cannot go below p = 0.0625, so the NB part of H3 is reported with a paired t-test as descriptive; the NB bank assignment was re-bin-packed per seed although Section 4 says fixed (edge cut 88.3-88.5%); Elliptic runs used 1 thread (FedSage+ 4) instead of the 4 fixed in Section 3, and NB runs used 2 (FedGTA, FedSpray), 6 (FedAvg, e2) and 8 (FedGCN) | scope and run time; found while writing Section 3 | after |
| 2026-12-13 | Correction to Section 14 (FedGCN row), not to the design: in the published FedGCN protocol clients encrypt their neighbor-feature contributions with homomorphic encryption, so the server does not see them in plaintext; each client still receives the summed features of its nodes' neighbors in other clients. The rows above that say the server sees every client's contribution refer to the protocol without encryption | check of the FedGCN paper (NeurIPS 2023, Section 4) | after |
| 2026-12-13 | Exploratory sensitivity outside the plan: FedSage+, FedSpray and FedSpray with PyTorch Geometric initialization rerun on N and R with the class-weighted loss of FedAvg (cap 50), seeds 42-61, 120 runs, compared with the unchanged E4 FedAvg runs and with their own unweighted runs; reported outside the Holm family of the main table. Six jobs ran at the same time on one machine, so their run times are not comparable with the main runs. Seeds 44 and 52 of FedSage+ on R were stopped by a Windows file lock and resumed from their saved checkpoint and random state. | Separates the unweighted reference loss from the method; `results_weighted_sens/` | after |
