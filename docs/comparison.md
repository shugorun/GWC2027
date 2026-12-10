# Comparison of the dictionaries

This is how the grounding probabilities of two graphs are compared with
the preservation index (paper Sections 4, 5.2 and 5.4), and how the
results of Sections 6 and 7 and Appendices C to E are made. The code
uses its own names for the paper's terms: the grounding probability g is
the grounding share (see [grounding.md](grounding.md)), the probability t
for a word's counterparts is the translation share, the groups are the
shuffle cells, the paper's preservation index P̃ is the normalized
preservation index (`normalized_preservation_index`), and the
unnormalized preservation index P is the preservation index
(`preservation_index`).

| Script | Writes, under `data/results/` |
|---|---|
| `comparison/01_compare_languages.py` | `comparison/<comparison>/<share>/analyses.tsv` (and `cell_rules/analyses.tsv`): the preservation index of each direction and analysis |
| `comparison/02_compare_with_itself.py` | `comparison/self_comparison/<graph>/<share>/`: the self comparison of one graph, the divisor of P̃ |
| `comparison/03_normalize_comparisons.py` | `comparison/normalized/<share>/normalized.tsv`: P̃ of every comparison and analysis |
| `comparison/04_compare_differences.py` | `comparison/differences/<share>/`: differences of two comparisons from one source, their intervals, p-values and contributions |
| `comparison/05_check_sense_range.py` | `comparison/sense_range_check/<share>/`: the check of the normalization |
| `comparison/06_check_english_nodes.py` | `comparison/english_nodes_check/<share>/`: the comparisons with the English headwords of both dictionaries |
| `comparison/07_measure_source_swap.py` | `comparison/source_swap/<share>/source_swap.tsv`: PWN's or Wiktionary's grounding shares against one target |
| `comparison/08_describe_comparison_cells.py` | `comparison/<comparison>/<share>/cells/`: contributions by group and cell sizes |
| `comparison/09_compare_mutual_pairs.py` | `mutual_pairs/jwn_pairs_kept.tsv`: the mutual pairs of JWN kept in PWN and in Wiktionary |

The columns of every file are described in the `*_io.py` modules of
`src/defgraph/comparison/` and `src/defgraph/mutual_pairs/`.

## 1. The comparisons

A comparison pairs two graphs and is read in both directions, from a
source graph to a target graph. Its translations are the headwords of the
target with a sense in a synset where the source headword has one; in
the comparisons by the same headword, the same headword in the other
graph. A Wiktionary headword takes the synsets of the same headword in
pwn/shared/L1.

| Comparison | Graphs | Translations | Directions |
|---|---|---|---|
| `main_comparison` | pwn/shared/L1, jwn/all/L1 | shared synsets | `pwn_to_jwn`, `jwn_to_pwn` |
| `wiktionary_jwn` | wkt/pwn_shared/L1, jwn/all/L1 | shared synsets | `wkt_to_jwn`, `jwn_to_wkt` |
| `wiktionary_shared` | pwn/shared/L1, wkt/pwn_shared/L1 | same headword | `pwn_to_wkt`, `wkt_to_pwn` |
| `wiktionary_shared_synsets` | pwn/shared/L1, wkt/pwn_shared/L1 | shared synsets | `pwn_to_wkt`, `wkt_to_pwn` |
| `sense_range` | pwn/shared/L1, pwn/all/L1 | same headword | `shared_to_all`, `all_to_shared` |
| `sense_range_synsets` | pwn/shared/L1, pwn/all/L1 | shared synsets | `shared_to_all`, `all_to_shared` |

In each direction the candidates are the cycle nodes of the source graph:
the nodes that still lie on a cycle after the covered edges are removed
([grounding.md](grounding.md) §1). Every other node has grounding share
0. An analysis keeps the candidates with at least one translation (the
comparison set U of the paper).

## 2. The unnormalized preservation index

- **Translation share.** For a source node, the probability that a
  grounding set of the target, drawn in the same way, holds at least one
  of its translations: one minus the product, over the strongly connected
  components of the target, of the probability that the component's set
  holds none of them (counted jointly from the snapshots in the Core;
  exact elsewhere).
- **Overlap.** The sum over source nodes of grounding share times
  translation share, divided by the sum of their grounding shares.
- **Shuffle cells.** Source nodes of one part of speech with the same band
  of sense count and of translation count (five bands of each; ten as a
  check). What the sense tables fix is held; what the definitions produce
  (in-degree and out-degree) is not, since agreement in those is part of
  what the comparison measures. The band of a value is the number of
  bands times the share of nodes with a smaller value, rounded down.
- **Preservation index** (P in the paper). How far the overlap rises above its mean over
  all shuffles of the grounding shares within the cells, as a share of the
  largest rise any shuffle could give. The shuffle mean and the largest
  overlap are computed exactly. 10,000 shuffles give the p-value (one plus
  the number of shuffles whose overlap is at least the observed one,
  divided by 10,001) and the 99th percentile at chance.
- **Monte Carlo error** of the index and of the overlap ratio: 1,000
  resamples of the 40 batches within each chain, each graph
  independently (for the random-order share, its draws in 40 groups in
  drawing order).
- **Analyses.** `main_cells` (the cells above, in 5 and 10 bands);
  `degrees_held` (in-degree and out-degree held as well, all four values
  in 3 bands); `core_only` (the cycle nodes of the source Core, with
  translations counted only among the target Core's nodes, cells rebuilt,
  in 5 bands).

## 3. The self comparison

Through synsets, a node's translations include its synonyms, so its
translation share is spread over them, and even a graph compared with
itself does not reach a preservation index of 1. The self comparison
measures how far it gets: each node's translations are the nodes of the
same graph with a sense in one of its synsets, itself included; a
Wiktionary node takes the synsets of the same headword in pwn/shared/L1.
By the same headword, the translation share equals the grounding share
and the index is 1; it is computed for the English graphs as a check.

- Analyses: those of the comparisons (§2) and the cell rules (§5).
- Monte Carlo error: both sides are the same drawn sets, so each resample
  draws the batches once and uses the draw on both sides (1,000
  resamples).
- Split runs: the index is computed again with the grounding shares from
  the first half of the runs and the translation shares from the second
  half, whose noise is not shared (split_halves.tsv).

## 4. The normalized preservation index

The normalized preservation index, P̃ in the paper (where it is called
the preservation index), is a comparison's preservation index divided by
the index of the self
comparison of its target graph, with the same analysis and number of
bands. By the same headword the divisor is 1. As a check of the
normalization, the index is also divided by the self comparison of the
source graph; §7 compares the two.

`comparison/03_normalize_comparisons.py` writes P̃ for every analysis of the
comparisons given, and for the cell rules of those that `--cell-rules`
names. A named comparison must have its cell rules, an unnamed one must
have none, and every name must be among the comparisons given, so that no
analysis is left out unseen.

## 5. The cell rules

Four analyses change only the cells of the main analysis: the main cells
in 3 bands, the degrees held in 5 bands, part of speech alone
(`pos_only`), and one cell for all kept nodes (`no_cells`). They show how
far an index, and a difference, depends on the cells (Appendices C.1 and
E). `comparison/01_compare_languages.py --analyses cell_rules` runs them with 10,000
shuffles and 1,000 resamples.

## 6. Differences of two comparisons from one source

Four pairs (`differences.DIFFERENCE_PAIRS`): from JWN, PWN against
Wiktionary (`jwn_to_pwn` and `jwn_to_wkt`); from PWN, JWN against
Wiktionary by the same headword (`pwn_to_jwn` and wiktionary_shared's
`pwn_to_wkt`) and through PWN synsets (`pwn_to_jwn` and
wiktionary_shared_synsets's `pwn_to_wkt`); from Wiktionary, PWN against
JWN, both through the PWN synsets of the same headword
(wiktionary_shared_synsets's `wkt_to_pwn` and wiktionary_jwn's
`wkt_to_jwn`).

- Nodes: the common source nodes, the source nodes with a translation in
  both targets. Each comparison makes its bands and cells among them, so
  its index here differs slightly from its index alone.
- Analyses: those of the self comparison, then `source_core`
  (`differences.SOURCE_CORE`): the common source nodes of `main_cells`
  that lie in the source graph's Core, compared as `main_cells` compares
  them. Their translations still count over the whole target graph, the
  bands and cells are made among them, and the divisor is the self
  comparison of `main_cells`. A node of a smaller component has a
  grounding share fixed by the shape of its component (0.5 in a component
  of two nodes), so its translations agree with it only when the target
  has the same small cycle. `core_only` also drops the translations
  outside the target Core, so the two analyses separate the source nodes
  of the smaller components from the translations that lie outside the
  target Core (paper Table 5).
- Differences: P̃, first minus second, and the indexes before division.
- Difference interval: the 2.5th to 97.5th percentiles of the difference
  over 2,000 resamples of the common source nodes with replacement, one
  draw for both comparisons; a drawn node keeps its cell, and the
  grounding shares, translation shares and divisors stay fixed. It
  describes the spread over headwords, not the Monte Carlo error of the
  shares.
- p-values: 10,000 shuffles of each comparison within its cells over the
  common source nodes, so that each index over these nodes has the
  p-value of the same nodes (p_values.tsv).
- Contributions: a source node's contribution is its grounding share
  times its excess translation share (its translation share minus the
  mean translation share of its cell). Each comparison's contributions
  over the common source nodes are summed by groups: the source nodes of
  the Core against those outside it, and the nodes with no translation in
  the target Core against the others (contributions.tsv).

## 7. Checks of the normalization and of the English headwords

`comparison/05_check_sense_range.py` (paper Appendix D, Table 7): from pwn/all/L1 to
pwn/shared/L1 the same headword needs no normalization, so the index
through synsets divided by pwn/shared/L1's self comparison should come
close to the index by the same headword, and closer than when divided by
pwn/all/L1's. Both rules are measured on the source nodes both keep, so
that the gap comes from the rule alone. The check divides the index
through synsets over these nodes by both self comparisons, each over all
its nodes with the same analysis and bands. It repeats this over those
of the nodes both rules keep all of whose senses lie in shared synsets,
with pwn/shared/L1's self comparison over the same nodes as well, and
counts the nodes with senses outside the shared synsets and their
grounding shares (outside_senses.tsv).

`comparison/06_check_english_nodes.py` (paper Appendix E): wkt/pwn_shared/L1 holds only
some of the headwords of pwn/shared/L1, so a JWN node can have PWN
translations Wiktionary lacks, and PWN has source nodes Wiktionary lacks.
The check gives both English dictionaries the same English headwords,
the nodes of wkt/pwn_shared/L1: pwn/shared/L1 keeps only their senses,
while its graph and grounding shares stay. From JWN, the translations in
PWN are English nodes only, and the index is divided by the self
comparison of PWN so limited; the comparison with Wiktionary is that of
wiktionary_jwn. From PWN, the source nodes are English nodes only. The
two comparisons from each source are compared as in §6.

## 8. Contributions and cell sizes

`comparison/08_describe_comparison_cells.py` (paper Appendices C.1 and C.2) sums, for
both directions and every analysis, the contributions of the kept source
nodes by the strongly connected component they lie in (the Core, or
another by its number of nodes: 2, 3-5, 6-50, 51+), by where their
translations lie in the target graph, by both, by part of speech, by the
Core against every other component, and by a translation in the target
Core against none there, and describes the cell sizes in nodes and in
grounding shares.

## 9. Source swap

`comparison/07_measure_source_swap.py` (paper Table 4) compares, into one target graph,
the grounding shares of pwn/shared/L1 with those of wkt/pwn_shared/L1,
over their common source nodes. A Wiktionary node takes the PWN synsets
of the same headword, so into jwn/all/L1 it has the translations of the
main comparison, and into pwn/shared/L1 those of PWN's self comparison.
The script checks that both sides' translation shares agree to 1e-12 and
stops otherwise. With the same nodes, translation shares and cells, the
two preservation indexes then differ only in the grounding shares. Into
JWN, the difference is how much more PWN's grounding shares agree with
JWN than those of an English dictionary written independently of PWN,
and the reproduced share (Wiktionary's index divided by PWN's) is the
part of PWN's agreement that Wiktionary also reaches. Into PWN, the
reproduced share is how far Wiktionary reaches PWN's agreement with
itself.

- Analyses: the whole graph (`main_cells`) and the Core (`core_only`), in
  five bands.
- Cells: part of speech, translation count and the sense count in both
  source graphs, since each side's grounding shares follow its own
  senses; as checks, PWN's sense count only and Wiktionary's only.
- p-values: 10,000 shuffles of each side within the cells.
- Intervals of the difference and of the reproduced share: 2,000
  resamples of the common source nodes, one draw for both sides, as for a
  difference interval.
- Normalized indexes: both indexes divided by the index of the target
  graph's self comparison through synsets (§3) with the same analysis and
  bands, jwn/all/L1's into JWN and pwn/shared/L1's into PWN. Dividing both
  indexes by one number leaves the reproduced share as it is.

PWN's index in a source swap is not the index of the main comparison or
of PWN's self comparison: it is taken over the common source nodes only,
with the swap's cells.

## 10. Mutual pairs kept across the dictionaries

`comparison/09_compare_mutual_pairs.py` (paper Section 7) asks whether two headwords
that define each other in JWN also do so in PWN and in Wiktionary. It
reads pwn/shared/L1, jwn/all/L1 and wkt/pwn_shared/L1, and first checks
that the edges of PWN and JWN are those their mentions make, and that
every Wiktionary node is a PWN node.

For each mutual pair (a, b) of JWN, the candidate pairs are two different
nodes among the English nodes, the nodes of wkt/pwn_shared/L1, which PWN
and Wiktionary share: one a translation of a and the other of b, each
taken only from the synsets whose JWN definition makes the edge. A pair
is kept in PWN (in Wiktionary) when one of its candidate pairs is a
mutual pair of pwn/shared/L1 (of wkt/pwn_shared/L1). The shares kept in
PWN and in Wiktionary are compared on the same pairs: their difference
with a 95% interval for paired shares. The pairs are counted all
together, and again by where they lie in JWN: a component of two nodes,
which the pair makes alone; the Core; another component.

## 11. The runs behind the paper

The runs are made in this order, since later steps read what earlier ones
write. Every script that takes them gets `--seed 326616542` and, unless
stated, `--share penalty_8`; `comparison/03_normalize_comparisons.py` and
`comparison/08_describe_comparison_cells.py` take no seed, and `comparison/09_compare_mutual_pairs.py`
takes neither option.

| Result | Command |
|---|---|
| The comparisons (Sections 6 and 7, Table 8) | `comparison/01_compare_languages.py --comparison <comparison>` for each comparison of §1 |
| The cell rules (Appendices C.1 and E) | `comparison/01_compare_languages.py --comparison <comparison> --analyses cell_rules` for main_comparison, wiktionary_jwn, wiktionary_shared and wiktionary_shared_synsets |
| Size penalty 16 and the random-order share (Appendix E) | `comparison/01_compare_languages.py --comparison main_comparison --share penalty_16`, and `--share random_order` |
| Self comparisons (Appendix D) | `comparison/02_compare_with_itself.py --graph <graph>` for pwn/shared/L1, jwn/all/L1, pwn/all/L1 and wkt/pwn_shared/L1, and with `--share penalty_16` and `--share random_order` for pwn/shared/L1 and jwn/all/L1 |
| P̃ (Table 8, Appendix D) | `comparison/03_normalize_comparisons.py --cell-rules main_comparison wiktionary_jwn wiktionary_shared wiktionary_shared_synsets`, and `comparison/03_normalize_comparisons.py --share <share> --comparisons main_comparison --cell-rules` for penalty_16 and random_order |
| Table 3, Table 5, Sections 6 and 7 | `comparison/04_compare_differences.py` |
| Table 7 (Appendix D) | `comparison/05_check_sense_range.py` |
| Appendix E (English headwords of both dictionaries) | `comparison/06_check_english_nodes.py` |
| Table 4 | `comparison/07_measure_source_swap.py` |
| Appendices C.1 and C.2 | `comparison/08_describe_comparison_cells.py --comparison <comparison>` for the comparisons of the cell rules |
| Mutual pairs (Section 7) | `comparison/09_compare_mutual_pairs.py` |

Each run takes from a few minutes to about an hour.

## 12. Limits

- The dictionaries describe the same synsets, so shared meaning can
  produce agreement that translation did not cause.
- Sense-table properties of the translations themselves are not held,
  and the top bands are wide.
- Nodes that share translations are not independent, so the p-values may
  be too small.
- Restricting the source nodes to cycle nodes is a convention.
- The normalization is an approximation: the self comparison says how far
  the target agrees with itself under its own synsets, not how far any
  source could agree with it. §7 checks it where the answer is known.
- The difference interval holds the shares and the cells fixed; it does
  not add the Monte Carlo error of the shares, which is far smaller.
- The source swap tells translation apart from agreement with a
  dictionary written independently of PWN, but not a basis shared by
  languages from one shared by English dictionaries: JWN is translated
  from PWN, so what Wiktionary shares with PWN can reach JWN through
  translation.
- Into PWN itself, a node is its own translation, so PWN's side holds a
  match that no other dictionary can reach, and the reproduced share into
  PWN comes out lower than into JWN for that reason too.
- A mutual pair counts as kept when any of its candidate pairs is a
  mutual pair, so a node with many translations has more chances.
