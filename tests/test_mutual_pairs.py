"""Tests for src/defgraph/mutual_pairs on the graphs of mutual_pair_example.py.

Expected values are worked out by hand in the comments, from the
definitions listed in mutual_pair_example.py.
"""

import pytest

from comparison_example import make_graph
from defgraph.comparison.translations import lend_pwn_senses
from defgraph.graph.types import DefinitionGraph, Edge, GraphParts, get_edge_sort_key
from defgraph.mutual_pairs.jwn_pairs import (
    JWN_PAIR_PLACES,
    KeptCounts,
    KeptRow,
    PairOutcome,
    count_kept,
    find_pair_sides,
    judge_pair,
    make_translation_lookup,
    measure_jwn_pairs,
    place_pairs,
)
from defgraph.mutual_pairs.mutual_pairs_io import format_kept_row, format_share
from defgraph.mutual_pairs.paired_test import (
    compare_paired_shares,
    find_difference_interval,
)
from defgraph.mutual_pairs.pairs import (
    check_edges_follow_mentions,
    check_nodes_are_included,
    find_defining_synsets,
    find_mutual_pairs,
    index_synsets,
    is_kept,
    list_candidate_pairs,
    make_node_pair,
)
from mutual_pair_example import (
    JWN_ID,
    make_jwn,
    make_pwn,
    make_synset,
    make_wiktionary,
    node,
)


def pair(first, second):
    """Return the pair of two nouns."""
    return make_node_pair(node(first), node(second))


def nodes(*lemmas):
    """Return the set of the nouns with these lemmas."""
    return frozenset(node(lemma) for lemma in lemmas)


def make_outcome(lemmas, candidate_pair_count, kept_in):
    """Return the outcome of a pair of nouns kept in "pwn", "wkt", "both" or "none"."""
    return PairOutcome(
        pair=pair(*lemmas),
        candidate_pair_count=candidate_pair_count,
        is_kept_in_pwn=kept_in in {"pwn", "both"},
        is_kept_in_wkt=kept_in in {"wkt", "both"},
    )


def make_lookup():
    """Return the JWN lookup with the Wiktionary nodes as English nodes."""
    jwn = make_jwn()
    jwn_index = index_synsets(jwn.senses, jwn.mentions)
    english_senses = lend_pwn_senses(make_wiktionary().senses, make_pwn().senses)
    return make_translation_lookup(jwn_index, english_senses)


def make_mutual_pairs():
    """Return the mutual pairs of PWN and of Wiktionary."""
    pwn_mutual_pairs = frozenset(find_mutual_pairs(make_pwn().graph.edges))
    wkt_mutual_pairs = frozenset(find_mutual_pairs(make_wiktionary().graph.edges))
    return pwn_mutual_pairs, wkt_mutual_pairs


# ------------------------------------------------------------------ pairs


def test_a_pair_puts_its_nodes_in_file_order():
    assert make_node_pair(node("b"), node("a")) == (node("a"), node("b"))
    assert make_node_pair(node("a"), node("b")) == (node("a"), node("b"))
    with pytest.raises(ValueError, match="two different nodes"):
        make_node_pair(node("a"), node("a"))


def test_mutual_pairs_by_hand():
    # See mutual_pair_example.py: JWN has the mutual pairs (ja, jb),
    # (jc, jd), (je, jf), and the edge jc -> ja without its reverse.
    edges = make_jwn().graph.edges
    assert find_mutual_pairs(edges) == (
        pair("ja", "jb"),
        pair("jc", "jd"),
        pair("je", "jf"),
    )
    # PWN: (b, e) and (c, d); b -> a and c -> h have no reverse.
    assert find_mutual_pairs(make_pwn().graph.edges) == (
        pair("b", "e"),
        pair("c", "d"),
    )
    # Wiktionary: (a, b) and (a, c); e -> d has no reverse.
    assert find_mutual_pairs(make_wiktionary().graph.edges) == (
        pair("a", "b"),
        pair("a", "c"),
    )


def test_candidate_pairs_by_hand():
    # {x, y} and {y, z}: x-y, x-z and y-z; y with itself is no pair, and
    # x-y counts once.
    candidate_pairs = list_candidate_pairs(nodes("x", "y"), nodes("y", "z"))
    assert candidate_pairs == {pair("x", "y"), pair("x", "z"), pair("y", "z")}
    # The same single node on both sides gives no candidate pair.
    assert list_candidate_pairs(nodes("g"), nodes("g")) == set()
    assert list_candidate_pairs(nodes(), nodes("g")) == set()


def test_a_pair_is_kept_when_a_candidate_pair_is_a_mutual_pair():
    mutual_pairs = {pair("a", "b")}
    assert is_kept({pair("a", "c"), pair("a", "b")}, mutual_pairs)
    assert not is_kept({pair("a", "c"), pair("b", "c")}, mutual_pairs)


def test_defining_synsets_by_hand():
    # ja has synsets 1 ("jb") and 5 ("jc"): only 1 mentions jb.
    jwn = make_jwn()
    index = index_synsets(jwn.senses, jwn.mentions)
    assert find_defining_synsets(index, node("ja"), node("jb")) == (make_synset(1),)
    assert find_defining_synsets(index, node("ja"), node("jc")) == (make_synset(5),)
    assert find_defining_synsets(index, node("jb"), node("jc")) == ()


def test_edges_must_follow_the_mentions():
    jwn = make_jwn()
    check_edges_follow_mentions(jwn)
    # One edge more than the mentions make: je -> jb.
    extra_edge = Edge(node("je"), node("jb"))
    edge_list = sorted([*jwn.graph.edges, extra_edge], key=get_edge_sort_key)
    graph = DefinitionGraph(jwn.graph.graph_id, jwn.graph.nodes, tuple(edge_list))
    broken = GraphParts(graph, jwn.senses, jwn.segments, jwn.mentions)
    message = r"1 only in edges.tsv, 0 only from mentions.tsv"
    with pytest.raises(ValueError, match=message):
        check_edges_follow_mentions(broken)


def test_every_wiktionary_node_must_be_a_pwn_node():
    check_nodes_are_included(make_wiktionary().graph.nodes, make_pwn().graph.nodes)
    with pytest.raises(ValueError, match="not a node of the other graph"):
        check_nodes_are_included(make_pwn().graph.nodes, make_wiktionary().graph.nodes)


# ------------------------------------------------------------------ paired test


def test_difference_interval_by_hand():
    # b 3, c 1, n 10: d = 0.2; variance (4 - 4/10)/100 = 0.036;
    # half width 1.96 * 0.1897367 = 0.3718839.
    difference, lower, upper = find_difference_interval(3, 1, 10)
    assert difference == pytest.approx(0.2, abs=1e-12)
    assert lower == pytest.approx(0.2 - 0.3718839, abs=1e-6)
    assert upper == pytest.approx(0.2 + 0.3718839, abs=1e-6)
    # All 4 pairs kept in the first only: d = 1, variance (4 - 16/4)/16 = 0.
    assert find_difference_interval(4, 0, 4) == pytest.approx(
        (1.0, 1.0, 1.0), abs=1e-12
    )
    with pytest.raises(ValueError, match="cannot hold"):
        find_difference_interval(3, 1, 3)
    with pytest.raises(ValueError, match="cannot hold"):
        find_difference_interval(0, 0, 0)


def test_no_test_over_no_pair():
    assert compare_paired_shares(0, 0, 0) is None
    test = compare_paired_shares(3, 1, 10)
    assert test is not None
    assert test.difference == pytest.approx(0.2, abs=1e-12)


def test_shares_as_text_by_hand():
    assert format_share(1, 3) == "0.333333"
    assert format_share(0, 0) == "undefined"


# ------------------------------------------------------------------ JWN pairs


def test_sides_follow_the_synsets_of_the_edges():
    # (ja, jb): synset 1 of ja mentions jb (-> a), synset 2 of jb mentions
    # ja (-> b). (jc, jd): synset 3 of jc (-> c), synset 4 of jd (-> d; h
    # is no Wiktionary node). (je, jf): synsets 7 and 8 hold only g, no
    # Wiktionary node.
    lookup = make_lookup()
    sides = find_pair_sides(pair("ja", "jb"), lookup)
    assert (sides.first_side, sides.second_side) == (nodes("a"), nodes("b"))
    sides = find_pair_sides(pair("jc", "jd"), lookup)
    assert (sides.first_side, sides.second_side) == (nodes("c"), nodes("d"))
    sides = find_pair_sides(pair("je", "jf"), lookup)
    assert (sides.first_side, sides.second_side) == (nodes(), nodes())
    # jb's definition never mentions jc, so there is no such edge.
    with pytest.raises(ValueError, match="no definition of"):
        find_pair_sides(pair("jb", "jc"), lookup)


def test_outcomes_by_hand():
    # (ja, jb) has a-b only, a Wiktionary mutual pair: Wiktionary only.
    # (jc, jd) has c-d only, a PWN mutual pair: PWN only. (je, jf) has no
    # English node, so no candidate pair.
    lookup = make_lookup()
    pwn_mutual_pairs, wkt_mutual_pairs = make_mutual_pairs()
    outcomes = {}
    for lemmas in (("ja", "jb"), ("jc", "jd"), ("je", "jf")):
        sides = find_pair_sides(pair(*lemmas), lookup)
        outcomes[lemmas[0]] = judge_pair(sides, pwn_mutual_pairs, wkt_mutual_pairs)
    assert outcomes["ja"] == make_outcome(("ja", "jb"), 1, "wkt")
    assert outcomes["jc"] == make_outcome(("jc", "jd"), 1, "pwn")
    assert outcomes["je"] is None


def test_counts_put_each_pair_in_one_place():
    # One pair of each place: both, PWN only, Wiktionary only, neither;
    # 1 + 2 + 3 + 4 = 10 candidate pairs.
    outcomes = [
        make_outcome(("a", "b"), 1, "both"),
        make_outcome(("a", "c"), 2, "pwn"),
        make_outcome(("a", "d"), 3, "wkt"),
        make_outcome(("a", "e"), 4, "none"),
    ]
    assert count_kept(outcomes) == KeptCounts(
        pair_count=4,
        candidate_pair_total=10,
        both_count=1,
        pwn_only_count=1,
        wkt_only_count=1,
    )


def test_kept_row_by_hand():
    # 3 JWN mutual pairs, 2 with one candidate pair each; (jc, jd) PWN
    # only, (ja, jb) Wiktionary only: PWN 1 of 2, Wiktionary 1 of 2.
    # Difference (1 - 1)/2 = 0; variance (2 - 0)/4 = 0.5; half width
    # 1.96 * 0.7071068 = 1.3859293.
    jwn_mutual_pairs = find_mutual_pairs(make_jwn().graph.edges)
    row = measure_jwn_pairs(jwn_mutual_pairs, make_lookup(), make_mutual_pairs())
    assert row.jwn_pair_count == 3
    assert row.counts == KeptCounts(
        pair_count=2,
        candidate_pair_total=2,
        both_count=0,
        pwn_only_count=1,
        wkt_only_count=1,
    )
    assert format_kept_row("all", row) == [
        "all",
        "3",
        "2",
        "2",
        "1.000000",
        "1",
        "0.500000",
        "1",
        "0.500000",
        "0",
        "1",
        "1",
        "0.000000",
        "-1.385929",
        "1.385929",
    ]


def test_a_row_over_no_pair_has_no_share():
    # (je, jf) alone has no candidate pair: no share, mean or difference.
    row = measure_jwn_pairs([pair("je", "jf")], make_lookup(), make_mutual_pairs())
    assert row == KeptRow(
        jwn_pair_count=1,
        counts=KeptCounts(0, 0, 0, 0, 0),
        test=None,
    )
    values = format_kept_row("two_node_component", row)
    assert values[:4] == ["two_node_component", "1", "0", "0"]
    assert values[4] == "undefined"
    assert values[6] == "undefined"
    assert values[8] == "undefined"
    assert values[12:] == ["undefined"] * 3


def test_pairs_are_placed_by_their_component():
    # Core p, q, r, s (p -> q -> r -> s -> p and q -> p) holds the pair
    # (p, q); t, u, v (t -> u -> v -> t and u -> t) holds (t, u); w and x
    # make a component of two nodes alone. The order given is kept.
    edge_pairs = [("p", "q"), ("q", "p"), ("q", "r"), ("r", "s"), ("s", "p")]
    edge_pairs += [("t", "u"), ("u", "t"), ("u", "v"), ("v", "t")]
    edge_pairs += [("w", "x"), ("x", "w")]
    graph = make_graph(JWN_ID, edge_pairs)
    pairs = [pair("w", "x"), pair("t", "u"), pair("p", "q")]
    placed = place_pairs(pairs, graph)
    assert list(placed) == list(JWN_PAIR_PLACES)
    assert placed["all"] == pairs
    assert placed["two_node_component"] == [pair("w", "x")]
    assert placed["Core"] == [pair("p", "q")]
    assert placed["other_component"] == [pair("t", "u")]
    # p and t lie in two components, as no mutual pair can.
    with pytest.raises(ValueError, match="do not lie in one component"):
        place_pairs([pair("p", "t")], graph)


def test_the_example_pairs_lie_outside_the_core():
    # mutual_pair_example.py: each JWN pair is a component of two nodes,
    # and the Core jg, jh, ji holds none.
    jwn = make_jwn()
    placed = place_pairs(find_mutual_pairs(jwn.graph.edges), jwn.graph)
    assert placed["two_node_component"] == placed["all"]
    assert len(placed["all"]) == 3
    assert placed["Core"] == placed["other_component"] == []


def test_pairs_need_one_largest_component():
    # Two components of two nodes each: no single Core, so no place.
    graph = make_graph(JWN_ID, [("p", "q"), ("q", "p"), ("w", "x"), ("x", "w")])
    with pytest.raises(ValueError, match="no single one is the Core"):
        place_pairs([pair("p", "q")], graph)
