"""Whether the mutual pairs of JWN are kept in PWN and in Wiktionary.

Nothing here reads or writes a file. The English nodes are the nodes of
wkt/pwn_shared/L1, every one of which is a node of pwn/shared/L1
(pairs.check_nodes_are_included), so PWN and Wiktionary get the same
candidate pairs, and only the definitions that make their edges differ.

The English nodes that may stand for each node of a JWN mutual pair
(a, b), its side, follow the narrower form of the candidate pair for JWN:
the English nodes with a sense of pwn/shared/L1 in a synset of a whose
JWN definition mentions b, and those of the synsets of b whose JWN
definition mentions a. A JWN pair with at least one candidate pair is
kept in PWN (Wiktionary) when one of them is a mutual pair of
pwn/shared/L1 (wkt/pwn_shared/L1). The share kept in PWN and the share
kept in Wiktionary are taken over the same pairs, so they are compared as
paired shares (paired_test.py).

The pairs are also counted by where they lie in JWN. Both nodes of a
mutual pair lie in one strongly connected component: one of two nodes,
which the pair makes alone and whose grounding shares its shape fixes;
the Core; or another component.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from dataclasses import dataclass

from defgraph.graph.types import DefinitionGraph, Node, Sense
from defgraph.kernel.components import choose_core, find_components
from defgraph.mutual_pairs.paired_test import PairedTest, compare_paired_shares
from defgraph.mutual_pairs.pairs import (
    NodePair,
    SynsetIndex,
    collect_synset_nodes,
    find_defining_synsets,
    group_nodes_by_synset,
    is_kept,
    list_candidate_pairs,
)

# Where a JWN mutual pair lies in JWN: every pair, then those that make a
# component of two nodes alone, those in the Core, and those in another
# component.
ALL_PAIRS = "all"
TWO_NODE_COMPONENT = "two_node_component"
CORE_COMPONENT = "Core"
OTHER_COMPONENT = "other_component"
JWN_PAIR_PLACES = (ALL_PAIRS, TWO_NODE_COMPONENT, CORE_COMPONENT, OTHER_COMPONENT)
# The nodes of a pair: a component of this many nodes is the pair alone.
PAIR_NODE_COUNT = 2


@dataclass(frozen=True, slots=True)
class TranslationLookup:
    """What the sides of a JWN pair are found from.

    jwn_index holds the senses and mentions of jwn/all/L1;
    english_nodes_by_synset the English nodes with a sense of
    pwn/shared/L1 in each synset.
    """

    jwn_index: SynsetIndex
    english_nodes_by_synset: dict[str, tuple[Node, ...]]


@dataclass(frozen=True, slots=True)
class PairSides:
    """A JWN pair and the English nodes that may stand for each of its nodes.

    first_side stands for pair[0], second_side for pair[1].
    """

    pair: NodePair
    first_side: frozenset[Node]
    second_side: frozenset[Node]


@dataclass(frozen=True, slots=True)
class PairOutcome:
    """Whether a JWN pair with candidate pairs is kept in PWN and in Wiktionary."""

    pair: NodePair
    candidate_pair_count: int
    is_kept_in_pwn: bool
    is_kept_in_wkt: bool


@dataclass(frozen=True, slots=True)
class KeptCounts:
    """How many JWN pairs are kept where.

    pair_count counts the pairs with a candidate pair, and
    candidate_pair_total their candidate pairs. A pair kept in PWN is
    counted in both_count or pwn_only_count, one kept in Wiktionary in
    both_count or wkt_only_count.
    """

    pair_count: int
    candidate_pair_total: int
    both_count: int
    pwn_only_count: int
    wkt_only_count: int


@dataclass(frozen=True, slots=True)
class KeptRow:
    """The JWN mutual pairs kept in PWN and in Wiktionary.

    jwn_pair_count counts all the JWN mutual pairs, with a candidate pair
    or not; test compares the share kept in PWN with the share kept in
    Wiktionary (None when no pair has a candidate pair).
    """

    jwn_pair_count: int
    counts: KeptCounts
    test: PairedTest | None


def find_defining_side(
    defined_node: Node, used_node: Node, lookup: TranslationLookup
) -> frozenset[Node]:
    """Return the English nodes of the synsets that make used_node -> defined_node.

    Parameters
    ----------
    defined_node
        A node of a JWN mutual pair.
    used_node
        The other node of the pair.
    lookup
        The senses and mentions of JWN, and the English nodes of every
        synset.

    Returns
    -------
    frozenset[Node]
        The English nodes with a sense in a synset of defined_node whose
        JWN definition mentions used_node.

    Raises
    ------
    ValueError
        If no definition of defined_node mentions used_node, which the
        edge between them says cannot happen.
    """
    synsets = find_defining_synsets(lookup.jwn_index, defined_node, used_node)
    if not synsets:
        message = f"no definition of {defined_node} mentions {used_node}"
        message += ", though an edge says one does"
        raise ValueError(message)
    return collect_synset_nodes(synsets, lookup.english_nodes_by_synset)


def find_pair_sides(pair: NodePair, lookup: TranslationLookup) -> PairSides:
    """Find the sides of a JWN mutual pair.

    Parameters
    ----------
    pair
        A mutual pair of jwn/all/L1.
    lookup
        The senses and mentions of JWN, and the English nodes of every
        synset.

    Returns
    -------
    PairSides
        The English nodes that may stand for each node of the pair.
    """
    first, second = pair
    return PairSides(
        pair=pair,
        first_side=find_defining_side(first, second, lookup),
        second_side=find_defining_side(second, first, lookup),
    )


def judge_pair(
    sides: PairSides,
    pwn_mutual_pairs: Container[NodePair],
    wkt_mutual_pairs: Container[NodePair],
) -> PairOutcome | None:
    """Tell whether a JWN pair is kept in PWN and in Wiktionary.

    Parameters
    ----------
    sides
        The pair and its sides.
    pwn_mutual_pairs
        The mutual pairs of pwn/shared/L1.
    wkt_mutual_pairs
        The mutual pairs of wkt/pwn_shared/L1.

    Returns
    -------
    PairOutcome | None
        The outcome, or None when the pair has no candidate pair (its
        sides are empty, or each holds only the same one node).
    """
    candidate_pairs = list_candidate_pairs(sides.first_side, sides.second_side)
    if not candidate_pairs:
        return None
    return PairOutcome(
        pair=sides.pair,
        candidate_pair_count=len(candidate_pairs),
        is_kept_in_pwn=is_kept(candidate_pairs, pwn_mutual_pairs),
        is_kept_in_wkt=is_kept(candidate_pairs, wkt_mutual_pairs),
    )


def count_kept(outcomes: Iterable[PairOutcome]) -> KeptCounts:
    """Count the JWN pairs kept in PWN, in Wiktionary, and in both.

    Parameters
    ----------
    outcomes
        The outcomes of some JWN pairs with candidate pairs.

    Returns
    -------
    KeptCounts
        The counts.
    """
    pair_count = 0
    candidate_pair_total = 0
    both_count = 0
    pwn_only_count = 0
    wkt_only_count = 0
    for outcome in outcomes:
        pair_count += 1
        candidate_pair_total += outcome.candidate_pair_count
        if outcome.is_kept_in_pwn and outcome.is_kept_in_wkt:
            both_count += 1
        elif outcome.is_kept_in_pwn:
            pwn_only_count += 1
        elif outcome.is_kept_in_wkt:
            wkt_only_count += 1
    return KeptCounts(
        pair_count=pair_count,
        candidate_pair_total=candidate_pair_total,
        both_count=both_count,
        pwn_only_count=pwn_only_count,
        wkt_only_count=wkt_only_count,
    )


def make_translation_lookup(
    jwn_index: SynsetIndex, english_senses: Iterable[Sense]
) -> TranslationLookup:
    """Gather what the sides of JWN pairs are found from.

    Parameters
    ----------
    jwn_index
        The senses and mentions of jwn/all/L1.
    english_senses
        The senses of pwn/shared/L1 whose node is an English node: for the
        Wiktionary nodes, those comparison.translations.lend_pwn_senses
        lends them.

    Returns
    -------
    TranslationLookup
        The JWN senses and mentions, and the English nodes of every synset.
    """
    return TranslationLookup(
        jwn_index=jwn_index,
        english_nodes_by_synset=group_nodes_by_synset(english_senses),
    )


def measure_jwn_pairs(
    jwn_mutual_pairs: Iterable[NodePair],
    lookup: TranslationLookup,
    mutual_pairs: tuple[Container[NodePair], Container[NodePair]],
) -> KeptRow:
    """Judge every JWN mutual pair, count where they are kept, and compare.

    Parameters
    ----------
    jwn_mutual_pairs
        The mutual pairs of jwn/all/L1.
    lookup
        The senses and mentions of JWN, and the English nodes of every
        synset.
    mutual_pairs
        The mutual pairs of pwn/shared/L1, then of wkt/pwn_shared/L1.

    Returns
    -------
    KeptRow
        The counts over the pairs with a candidate pair, and the paired
        comparison of the share kept in PWN with the share kept in
        Wiktionary.
    """
    pwn_mutual_pairs, wkt_mutual_pairs = mutual_pairs
    jwn_pair_count = 0
    outcomes = []
    for pair in jwn_mutual_pairs:
        jwn_pair_count += 1
        sides = find_pair_sides(pair, lookup)
        outcome = judge_pair(sides, pwn_mutual_pairs, wkt_mutual_pairs)
        if outcome is not None:
            outcomes.append(outcome)
    counts = count_kept(outcomes)
    return KeptRow(
        jwn_pair_count=jwn_pair_count,
        counts=counts,
        test=compare_paired_shares(
            counts.pwn_only_count, counts.wkt_only_count, counts.pair_count
        ),
    )


def place_pairs(
    pairs: Iterable[NodePair], graph: DefinitionGraph
) -> dict[str, list[NodePair]]:
    """Sort mutual pairs by the strongly connected component they lie in.

    Parameters
    ----------
    pairs
        Mutual pairs of the graph, in the order to keep.
    graph
        The definition graph; its Core is its one largest component.

    Returns
    -------
    dict[str, list[NodePair]]
        For each place of JWN_PAIR_PLACES, in that order, its pairs in the
        order given: ALL_PAIRS holds every pair, and each pair also lies in
        exactly one of the other three.

    Raises
    ------
    ValueError
        If the graph has no single largest component (kernel.components.
        choose_core), or the two nodes of a pair do not lie in one
        component, as the nodes of a mutual pair must.
    """
    components = find_components(graph)
    core = choose_core(components)
    component_numbers = {}
    for number, component in enumerate(components):
        for node in component.nodes:
            component_numbers[node] = number
    placed: dict[str, list[NodePair]] = {}
    for place in JWN_PAIR_PLACES:
        placed[place] = []
    for pair in pairs:
        pair_number = component_numbers.get(pair[0])
        if pair_number is None or component_numbers.get(pair[1]) != pair_number:
            message = f"the nodes of {pair} do not lie in one component"
            raise ValueError(message)
        placed[ALL_PAIRS].append(pair)
        placed[_name_place(components[pair_number], core)].append(pair)
    return placed


def _name_place(component: DefinitionGraph, core: DefinitionGraph) -> str:
    """Name the place of a pair from the component it lies in."""
    if component is core:
        return CORE_COMPONENT
    if len(component.nodes) == PAIR_NODE_COUNT:
        return TWO_NODE_COMPONENT
    return OTHER_COMPONENT
