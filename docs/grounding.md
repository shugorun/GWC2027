# Grounding probabilities

This is how the grounding probability of every headword is estimated
(paper Sections 3.2 and 5.3, Appendix A) and how it is compared with the
share of minimum grounding sets on small subgraphs (Appendix B). In the
code the grounding probability is called the grounding share, and the one
the paper uses is the penalized random-order share. The scripts read the
graphs of [graph_format.md](graph_format.md) and find their Cores as
[kernel_and_core.md](kernel_and_core.md) describes.

| Script | Writes |
|---|---|
| `grounding/01_estimate_grounding_shares.py` | `data/results/grounding/<graph>/<share>/`: the grounding share of every node, the set sizes, the checks of the Markov chains, and the snapshots of the Core |
| `grounding/02_summarize_grounding_run.py` | `data/results/grounding_summary/<graph>/<share>/summary.tsv`: set sizes, checks and Monte Carlo errors of one run |
| `grounding/03_validate_grounding_shares.py` | `data/results/validation/<graph>/`: the sampled subgraphs and the comparison of their shares |

`<share>` is `penalty_8` (the grounding probability of the paper),
`penalty_16` or `random_order`. The columns of every file are described
in `src/defgraph/grounding/grounding_io.py` and
`src/defgraph/validation/validation_io.py`.

## 1. Grounding shares

- A grounding set is a set of nodes whose removal leaves the graph, or
  one of its strongly connected components, without a cycle (paper
  Section 3.1). A node of a grounding set is redundant when the set is
  still a grounding set without it, and a grounding set is minimal when
  it has no redundant node. Random-order pruning (the paper's
  minimization) goes through the nodes of a grounding set in a uniformly
  random order and removes each node that is redundant at that moment;
  what is left is a minimal grounding set.
- A grounding share is the probability that a node is in a minimal
  grounding set drawn in a stated way. The paper's grounding probability
  is the penalized random-order share with size penalty 8: a grounding set
  is drawn so that each extra node makes it 8 times less likely, and its
  redundant nodes are then removed one at a time in a random order. Size
  penalty 16 and the random-order share (each node put back in a random
  order if it closes no cycle) are reported as checks.
- The grounding sets of a graph are those of its strongly connected
  components taken together. Each component other than the Core has at
  most 15 nodes, and its grounding sets are listed exactly. On the Core
  the shares are estimated with Markov chains of heat-bath updates; after
  the burn-in, a snapshot of the chain's set is taken at regular
  intervals and made minimal by random-order pruning in a fresh random
  order.
- A covered edge is an edge inside a strongly connected component, not
  one of the two edges of a mutual pair (two nodes with edges both
  ways), that lies on no cycle once the edges
  of mutual pairs are set aside: every cycle through it passes both nodes
  of a mutual pair, so removing it changes no grounding set (paper
  Appendix A.3; `src/defgraph/grounding/covered_edges.py`). The chains
  keep the covered edges. A cycle node is a node that still lies on a
  cycle after the covered edges are removed; every other node is in no
  minimal grounding set, so its grounding share is 0. A cycle node is not
  the same as a node on a cycle of the graph, which may lie only on
  cycles through covered edges.

## 2. Run settings

- The main seed is 326616542. Every random generator gets a seed derived
  by SHA-256 from the main seed and its role (chain: graph, size penalty,
  chain number, attempt number; shuffles and resampling: direction, size
  penalty, number of bands, analysis).
- Per graph and size penalty: 8 Markov chains, two for each way to start:
  all nodes in the set; a random-order grounding set; the rule of the
  random-order grounding set applied to nodes sorted by degree (in-degree
  plus out-degree inside the Core), low-degree nodes taken first into the
  rest (the nodes outside the set); the same, high-degree nodes first.
- Burn-in 2,000 sweeps; a snapshot every 5 sweeps; 3,000 snapshots per
  chain at size penalty 8 and 6,000 at 16; 40 batches per chain. The
  random-order share comes from 10,000 drawn sets in the Core.
- Every snapshot and drawn set is checked before it is saved, by Kahn's
  algorithm on the rest with all edges and by bitset reachability for
  minimality. A failure stops the run.

## 3. Checks of each Markov chain run

Checks 1 and 2 use the set size before and after pruning; checks 3 and 4
use the node shares of each chain (paper Appendix A.6).

1. Drift in one chain: second-half mean minus first-half mean, divided by
   its standard error from the 20 batch means of each half. Flag above 4
   in absolute value.
2. Drift over all chains: the mean of that difference over the 8 chains,
   divided by its standard error over the chains. Flag above 4 in
   absolute value.
3. Between-start ratio: the mean squared difference of node shares
   between chains with different ways to start, divided by that between
   chains with the same way. Flag above 1.1.
4. A chain far from the others: each chain's mean squared distance of
   node shares to the mean of the other seven, divided by the median of
   these distances. Flag above 1.5.

When the number a check divides by is 0, the check's value is 0 if the
number divided is 0 too (nothing moved), which does not flag, and plus or
minus infinity otherwise, which flags. If any check flags, the run is
repeated once with the next attempt number, burn-in and snapshots
doubled, and the repeat's estimates are used (`--no-repeat` turns the
repeat off and only reports the flags). Every run of the paper passed its
checks.

## 4. Summaries

`grounding/02_summarize_grounding_run.py` reads the files of one run and writes the
number of chains and sets, the Core's mean set size, the mean size of the
grounding sets of the whole graph, the checks and the Monte Carlo errors
of the shares (paper Table 2 and Appendix A.6).

## 5. Validation on sampled subgraphs

The minimum-set share, the share of the minimum grounding sets that hold
a node, can be computed only on small graphs. For each graph of the main
comparison (jwn/all/L1 and pwn/shared/L1), sampled subgraphs are drawn
from the Core and the grounding shares are compared with it there (paper
Appendix B, Table 6). Nothing here compares the two languages.

**Sampled subgraphs.**

- A start node is drawn uniformly. A first path of at most 6 steps leads
  from it back to itself. Then, up to 300 times, a node of the subgraph
  and one of its out-neighbors outside are drawn, and the shortest path
  of at most 4 steps from that neighbor back into the subgraph is added,
  until the subgraph reaches its target size. A path that would make it
  larger than the largest size of its draw is not added. The subgraph
  holds every edge of the Core between its nodes.
- Small subgraphs: target sizes drawn uniformly from 6 to 16 nodes; 100
  kept in each size range of 6-9, 10-12 and 13-16 nodes.
- Larger subgraphs: target sizes drawn uniformly from 20 to 60 nodes; 50
  kept in each size range of 20-29, 30-44 and 45-60 nodes.
- A subgraph whose size falls in no size range, or in one already full,
  is dropped, and so is one with the same nodes as a subgraph already
  kept. Every grown subgraph is counted by what became of it
  (draws.tsv).

**Shares on a sampled subgraph.**

- Minimum-set share: on small subgraphs every minimum grounding set is
  listed exactly. On larger ones, OR-Tools CP-SAT lists them: one worker,
  seed 1, a deterministic time of 20 per solve, at most 3,000 sets. A
  subgraph it cannot list (too many sets, or out of time) is skipped and
  counted. Every set is checked by an independent checker.
- The penalized random-order share at size penalties 8 and 16, and the
  random-order share, with the mean size of their grounding sets: exact
  on small subgraphs. On larger ones, each penalized share comes from 8
  Markov chains (two for each way to start), with a burn-in of 500 sweeps
  and 2,500 snapshots taken every 2 sweeps; the random-order share from
  10,000 drawn sets.

**Measures.** On each subgraph, for each kind of grounding share: the
Pearson correlation with the minimum-set share over the nodes of the
subgraph (not defined when either share is the same at every node), the
mean absolute difference from the minimum-set share, and the size ratio
(the mean size of the kind's grounding sets divided by the size of a
minimum grounding set). For each size range, over all its subgraphs and
again over those with two or more minimum grounding sets: the median and
the 10th percentile of the defined correlations, the number of subgraphs
whose correlation is not defined, and the means of the other two measures
(summary.tsv). groups.tsv gives, for each size range, the mean difference
between a node's share and its minimum-set share by out-degree, by part
of speech, and by whether the node lies in a mutual pair.

## 6. The runs behind the paper

| Result | Command |
|---|---|
| Grounding probabilities of the four graphs (Sections 5.3 and 6) | `grounding/01_estimate_grounding_shares.py --graph <graph> --size-penalty 8 --seed 326616542` for pwn/shared/L1, jwn/all/L1, pwn/all/L1 and wkt/pwn_shared/L1 |
| Size penalty 16 and the random-order share (Appendix E) | `--size-penalty 16 --snapshots-per-chain 6000` and `--random-order`, for pwn/shared/L1 and jwn/all/L1 |
| Table 2 (set sizes), Appendix A.6 | `grounding/02_summarize_grounding_run.py --graph <graph> --share <share>` for each run above |
| Table 6, Appendix B | `grounding/03_validate_grounding_shares.py --graph <graph> --seed 326616542` for pwn/shared/L1 and jwn/all/L1 |

The runs of pwn/all/L1 and wkt/pwn_shared/L1 were made with
`--no-repeat`; no check of theirs flagged, so nothing would have been
repeated. With the chains run in parallel (`--workers 6`, or 8 for
wkt/pwn_shared/L1), one run took from half an hour to an hour and a half
on a desktop computer, and the validation of one graph from 15 to 30
minutes.

## 7. Limits

- The sampled subgraphs are small, so their results describe the shares
  on small graphs only; they are not claimed to hold on the whole Core.
- Subgraphs are grown from paths that leave and come back, so they favor
  dense parts of the Core.
- Larger subgraphs that CP-SAT cannot list are skipped and counted, so the
  larger size ranges may favor subgraphs with fewer minimum grounding
  sets.
