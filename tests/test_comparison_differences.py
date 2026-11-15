"""Tests for src/defgraph/comparison/differences.py.

Expected values are worked out by hand in the comments, or are invariants:
the index from cell numbers equals the index of overlap.py from cells as
lists of positions, on the same values.
"""

import random

import numpy as np
import pytest

from comparison_example import make_example_languages
from defgraph.comparison.cell_descriptions import name_components
from defgraph.comparison.differences import (
    DIFFERENCE_ANALYSES,
    NodeShares,
    compare_node_shares,
    find_cell_index,
    find_common_source_nodes,
    find_interval,
    find_measured_analysis,
    find_node_shares,
    find_pair_contributions,
    find_pair_nodes,
    find_pair_p_values,
    find_self_rule,
    list_pair_graphs,
    measure_difference,
    normalize_index,
    resample_index_pairs,
    subtract_indexes,
)
from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    SAME_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    make_direction,
)
from defgraph.comparison.self_comparison import find_point_measures
from defgraph.graph.types import GraphId, Node
from test_comparison_directions import make_wiktionary_languages


def nodes(*lemmas):
    """Return nouns with the given lemmas."""
    return tuple(Node(lemma, "n") for lemma in lemmas)


def make_shares(grounding, translation, cells):
    """Return NodeShares of nouns n0, n1, ... with the given values."""
    names = []
    for number in range(len(grounding)):
        names.append(f"n{number}")
    return NodeShares(
        nodes=nodes(*names),
        grounding_shares=np.array(grounding, dtype=np.float64),
        translation_shares=np.array(translation, dtype=np.float64),
        cell_numbers=np.array(cells, dtype=np.int64),
    )


def test_the_self_rule_of_each_target():
    wiktionary = GraphId("wkt", "pwn_shared", "L1")
    jwn = GraphId("jwn", "all", "L1")
    assert find_self_rule(SAME_HEADWORD_TRANSLATION, wiktionary) is None
    assert find_self_rule(SYNSET_TRANSLATION, jwn) == SYNSET_TRANSLATION
    # Through PWN headwords: into Wiktionary by lent synsets, into JWN or
    # PWN by their own synsets (wkt_to_jwn, wkt_to_pwn).
    assert find_self_rule(PWN_HEADWORD_TRANSLATION, wiktionary) == (
        PWN_HEADWORD_TRANSLATION
    )
    assert find_self_rule(PWN_HEADWORD_TRANSLATION, jwn) == SYNSET_TRANSLATION
    with pytest.raises(ValueError, match="unknown kind"):
        find_self_rule("lemma", jwn)


def test_normalizing_an_index():
    # 0.3 / 0.6 = 0.5; a missing index or divisor gives none.
    assert normalize_index(0.3, 0.6) == pytest.approx(0.5, abs=1e-12)
    assert normalize_index(None, 0.6) is None
    assert normalize_index(0.3, None) is None
    assert normalize_index(-0.1, 1.0) == pytest.approx(-0.1, abs=1e-12)
    with pytest.raises(ValueError, match="cannot divide"):
        normalize_index(0.3, 0.0)


def test_common_source_nodes_by_hand():
    # pwn_to_jwn keeps a-e (every cycle node has a translation);
    # pwn_to_wkt through PWN headwords keeps a-d (e takes no PWN synset in
    # make_wiktionary_languages). Common: a-d. core_only: a and b in the
    # first (c's u is not in the JWN Core), a, b, c in the second: a, b.
    source, target = make_example_languages()
    wiktionary, _, pwn_senses = make_wiktionary_languages()
    to_jwn = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    to_wkt = make_direction(
        "pwn_to_wkt", source, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert find_common_source_nodes(to_jwn, to_wkt, "main_cells") == frozenset(
        nodes("a", "b", "c", "d")
    )
    assert find_common_source_nodes(to_jwn, to_wkt, "core_only") == frozenset(
        nodes("a", "b")
    )
    back = make_direction("jwn_to_pwn", target, source, SYNSET_TRANSLATION)
    with pytest.raises(ValueError, match="start from different graphs"):
        find_common_source_nodes(to_jwn, back, "main_cells")


def make_pwn_pair():
    """Return pwn_to_jwn and pwn_to_wkt of the example, one source graph."""
    source, target = make_example_languages()
    wiktionary, _, pwn_senses = make_wiktionary_languages()
    to_jwn = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    to_wkt = make_direction(
        "pwn_to_wkt", source, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    return to_jwn, to_wkt


def test_the_analysis_each_difference_analysis_follows():
    # source_core follows main_cells in the same bands; every other
    # analysis follows itself, core_only included.
    assert find_measured_analysis(("source_core", 5)) == ("main_cells", 5)
    assert find_measured_analysis(("core_only", 5)) == ("core_only", 5)
    assert find_measured_analysis(("main_cells", 10)) == ("main_cells", 10)
    # The differences add source_core in 5 bands after the self
    # comparison's analyses, which start with main_cells 5.
    assert DIFFERENCE_ANALYSES[0] == ("main_cells", 5)
    assert DIFFERENCE_ANALYSES[-1] == ("source_core", 5)
    assert DIFFERENCE_ANALYSES.count(("source_core", 5)) == 1


def test_source_core_keeps_the_source_core_and_every_translation():
    # Common source nodes of main_cells: a-d (test above). The source Core
    # is a, b, c. source_core keeps a, b and c: c stays although its only
    # JWN translation u lies outside the JWN Core, which core_only counts
    # against it (a, b). d, of the mutual pair d and e, is a common node of
    # main_cells but lies outside the source Core, so it is dropped.
    to_jwn, to_wkt = make_pwn_pair()
    assert find_pair_nodes((to_jwn, to_wkt), ("source_core", 5)) == frozenset(
        nodes("a", "b", "c")
    )
    assert find_pair_nodes((to_jwn, to_wkt), ("core_only", 5)) == frozenset(
        nodes("a", "b")
    )
    assert find_pair_nodes((to_jwn, to_wkt), ("main_cells", 5)) == frozenset(
        nodes("a", "b", "c", "d")
    )
    with pytest.raises(ValueError, match="unknown analysis"):
        find_pair_nodes((to_jwn, to_wkt), ("source_cells", 5))


def test_measuring_source_core_on_the_example_by_hand():
    # Nodes a, b, c in one cell (one sense and one translation each).
    # pwn_to_jwn: g 0.5, 0.25, 0.25 (sum 1); t of x, y, u: 0.5, 0.25, 0.5
    # (u is half of the JWN mutual pair u, v). Overlap 0.25 + 0.0625 +
    # 0.125 = 0.4375; mean of t 1.25 / 3; largest overlap, g and t both
    # sorted, 0.25 * 0.25 + 0.25 * 0.5 + 0.5 * 0.5 = 0.4375: index 1.
    # pwn_to_wkt: t = g, index 1. Divided by 0.5 and 1: 2 - 1 = 1; before
    # division 0.
    to_jwn, to_wkt = make_pwn_pair()
    measures = measure_difference(
        (to_jwn, to_wkt), ("source_core", 5), (0.5, 1.0), 20, random.Random(1)
    )
    assert measures.common_source_node_count == 3
    assert measures.preservation_indexes == pytest.approx((1.0, 1.0), abs=1e-12)
    assert measures.normalized_difference == pytest.approx(1.0, abs=1e-12)
    assert measures.difference == pytest.approx(0.0, abs=1e-12)


def test_source_core_p_values_are_over_the_source_core_nodes():
    # Both directions of the pair keep the three nodes a, b, c, and each
    # row names the analysis source_core with the bands of main_cells.
    to_jwn, to_wkt = make_pwn_pair()
    named_pair = (
        "pwn_synsets",
        (
            ("main_comparison", "pwn_to_jwn"),
            ("wiktionary_shared_synsets", "pwn_to_wkt"),
        ),
    )
    rows = find_pair_p_values(
        named_pair,
        (to_jwn, to_wkt),
        ("source_core", 5),
        5,
        (random.Random(1), random.Random(2)),
    )
    assert [row.direction for row in rows] == ["pwn_to_jwn", "pwn_to_wkt"]
    for row in rows:
        assert (row.analysis, row.band_count) == ("source_core", 5)
        assert row.source_node_count == 3


def test_pair_contributions_over_the_source_core_by_hand():
    # source_core: a, b, c in one cell (test above). pwn_to_jwn: g 0.5,
    # 0.25, 0.25 and t 0.5, 0.25, 0.5, cell mean t 1.25 / 3. Contributions
    # a 0.5 * (0.5 - 5/12) = 1/24, b 0.25 * (0.25 - 5/12) = -1/24, c 0.25
    # * (0.5 - 5/12) = 1/48; all 1/48 = overlap 0.4375 minus mean 5/12. c
    # alone has no translation in the JWN Core (u): one node of three,
    # mean g 0.25, excess 0.5 - 5/12 = 1/12. pwn_to_wkt: t = g, cell mean
    # 1/3: a 0.5 / 6 = 1/12, b and c 0.25 * (-1/12) = -1/48 each; all 1/24,
    # every node with its translation (itself) in the Wiktionary Core.
    to_jwn, to_wkt = make_pwn_pair()
    named_pair = (
        "pwn_synsets",
        (
            ("main_comparison", "pwn_to_jwn"),
            ("wiktionary_shared_synsets", "pwn_to_wkt"),
        ),
    )
    rows = find_pair_contributions(
        named_pair,
        (to_jwn, to_wkt),
        ("source_core", 5),
        name_components(to_jwn.source.graph),
    )
    assert [row.direction for row in rows] == ["pwn_to_jwn", "pwn_to_wkt"]
    groups = []
    for row in rows:
        assert (row.analysis, row.band_count, row.node_count) == ("source_core", 5, 3)
        assert row.grounding_share_total == pytest.approx(1.0, abs=1e-12)
        by_key = {}
        for group in row.groups:
            by_key[(group.grouping, group.group)] = group
        groups.append(by_key)
    assert groups[0][("all", "all")].contribution_sum == pytest.approx(
        1 / 48, abs=1e-12
    )
    none_there = groups[0][("target_core_or_outside", "none_in_target_core")]
    assert none_there.node_count == 1
    assert none_there.grounding_share_sum == pytest.approx(0.25, abs=1e-12)
    assert none_there.contribution_sum == pytest.approx(1 / 48, abs=1e-12)
    assert none_there.translation_share_sum - none_there.cell_mean_sum == (
        pytest.approx(1 / 12, abs=1e-12)
    )
    assert groups[1][("all", "all")].contribution_sum == pytest.approx(
        1 / 24, abs=1e-12
    )
    assert groups[1][("target_core_or_outside", "any_in_target_core")].node_count == 3
    assert ("source_core_or_outside", "outside_core") not in groups[0]


def test_node_shares_by_hand():
    # From test_main_analysis_by_hand: grounding shares a 0.5, b 0.25,
    # d 0.5; translation shares a 0.5, b 0.25, d 0.25; one cell.
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    shares = find_node_shares(
        direction, ("main_cells", 5), frozenset(nodes("a", "b", "d"))
    )
    assert shares.nodes == nodes("a", "b", "d")
    assert shares.grounding_shares.tolist() == [0.5, 0.25, 0.5]
    assert shares.translation_shares.tolist() == [0.5, 0.25, 0.25]
    assert shares.cell_numbers.tolist() == [0, 0, 0]


def test_the_index_from_cell_numbers_by_hand():
    # The paper's toy group: g 0.6, 0.3, 0.1 and t 0.8, 0.2, 0.5 in one
    # cell: overlap 0.59, mean 0.5, largest 0.65: index 0.6.
    toy = make_shares([0.6, 0.3, 0.1], [0.8, 0.2, 0.5], [0, 0, 0])
    index = find_cell_index(
        toy.grounding_shares, toy.translation_shares, toy.cell_numbers
    )
    assert index == pytest.approx(0.6, abs=1e-12)
    # Node 0 drawn twice with node 1: g 0.6, 0.6, 0.3 and t 0.8, 0.8, 0.2:
    # overlap 1.02 / 1.5 = 0.68, mean 1.8 / 3 = 0.6, largest 0.68: index 1.
    drawn = np.array([0, 0, 1])
    index = find_cell_index(
        toy.grounding_shares[drawn],
        toy.translation_shares[drawn],
        toy.cell_numbers[drawn],
    )
    assert index == pytest.approx(1.0, abs=1e-12)
    # Equal translation shares in every cell: no index; nor without any
    # grounding share.
    flat = np.array([0.5, 0.5, 0.5])
    assert find_cell_index(toy.grounding_shares, flat, toy.cell_numbers) is None
    assert (
        find_cell_index(np.zeros(3), toy.translation_shares, toy.cell_numbers) is None
    )


def test_the_index_from_cell_numbers_equals_the_index_of_overlap_py():
    # Invariant on random values in four cells, one of them a single node.
    generator = np.random.default_rng(3)
    grounding = generator.random(20)
    translation = generator.random(20)
    cell_numbers = np.array([0] * 8 + [1] * 6 + [2] * 5 + [3], dtype=np.int64)
    cells = []
    for cell_number in range(4):
        cells.append(np.flatnonzero(cell_numbers == cell_number).tolist())
    expected = find_point_measures(grounding, translation, cells).preservation_index
    found = find_cell_index(grounding, translation, cell_numbers)
    assert found == pytest.approx(expected, abs=1e-12)


def test_resampled_index_pairs_use_one_draw_for_both():
    # Each resample's indexes equal those of overlap.py on the same drawn
    # nodes (an invariant); the draw is that of random.Random(5).choices
    # (stdlib), the same for both comparisons.
    first = make_shares([0.6, 0.3, 0.1, 0.4], [0.8, 0.2, 0.5, 0.1], [0, 0, 0, 0])
    second = make_shares([0.6, 0.3, 0.1, 0.4], [0.1, 0.9, 0.3, 0.6], [0, 0, 0, 0])
    pairs = resample_index_pairs(first, second, 3, random.Random(5))
    draws = random.Random(5)
    for first_index, second_index in pairs:
        drawn = draws.choices(range(4), k=4)
        expected = []
        for shares in (first, second):
            measures = find_point_measures(
                shares.grounding_shares[drawn],
                shares.translation_shares[drawn],
                [list(range(4))],
            )
            expected.append(measures.preservation_index)
        assert (first_index, second_index) == pytest.approx(expected, abs=1e-12)


def test_resampling_refuses_what_it_cannot_compare():
    first = make_shares([0.6, 0.3], [0.8, 0.2], [0, 0])
    other = make_shares([0.6], [0.8], [0])
    with pytest.raises(ValueError, match="hold different nodes"):
        resample_index_pairs(first, other, 3, random.Random(1))
    with pytest.raises(ValueError, match="at least 2 resamples"):
        resample_index_pairs(first, first, 1, random.Random(1))
    empty = make_shares([], [], [])
    with pytest.raises(ValueError, match="no common source node"):
        resample_index_pairs(empty, empty, 2, random.Random(1))
    # Two nodes with equal translation shares: no index in any resample.
    flat = make_shares([0.6, 0.3], [0.5, 0.5], [0, 0])
    assert resample_index_pairs(flat, flat, 2, random.Random(1)) == [
        (None, None),
        (None, None),
    ]


def test_the_interval_by_hand():
    # Values 1-5: the 2.5th percentile lies 0.025 * 4 = 0.1 above 1, the
    # 97.5th 0.975 * 4 = 3.9 above 1 (linear interpolation).
    assert find_interval([5.0, 1.0, 3.0, 2.0, 4.0]) == pytest.approx(
        (1.1, 4.9), abs=1e-12
    )
    # A value not defined in one resample leaves no interval.
    assert find_interval([1.0, None, 2.0]) is None
    with pytest.raises(ValueError, match="at least 2 values"):
        find_interval([1.0])


def test_subtracting_indexes_by_hand():
    # 0.3 / 0.5 - 0.2 / 1 = 0.4; before division 0.3 - 0.2 = 0.1.
    assert subtract_indexes((0.3, 0.2), (0.5, 1.0)) == pytest.approx(0.4, abs=1e-12)
    assert subtract_indexes((0.3, 0.2), (1.0, 1.0)) == pytest.approx(0.1, abs=1e-12)
    assert subtract_indexes((None, 0.2), (1.0, 1.0)) is None


def test_comparing_node_shares_by_hand():
    # First: the paper's toy group, index 0.6. Second: the same grounding
    # shares with t 0.2, 0.8, 0.5: overlap 0.12 + 0.24 + 0.05 = 0.41, mean
    # 0.5, largest 0.65: index -0.09 / 0.15 = -0.6. Divided by 0.5 and 1:
    # 1.2 + 0.6 = 1.8; before division 0.6 + 0.6 = 1.2.
    first = make_shares([0.6, 0.3, 0.1], [0.8, 0.2, 0.5], [0, 0, 0])
    second = make_shares([0.6, 0.3, 0.1], [0.2, 0.8, 0.5], [0, 0, 0])
    # random.Random(0) draws nodes 2, 2, 1 then 0, 1, 1 and so on (stdlib):
    # each of its first 4 draws holds two nodes, so every index is defined.
    measures = compare_node_shares((first, second), (0.5, 1.0), 4, random.Random(0))
    assert measures.common_source_node_count == 3
    assert measures.preservation_indexes == pytest.approx((0.6, -0.6), abs=1e-12)
    assert measures.normalized_difference == pytest.approx(1.8, abs=1e-12)
    assert measures.difference == pytest.approx(1.2, abs=1e-12)
    # An interval runs from its low end to its high end (invariant).
    assert measures.normalized_interval is not None
    assert measures.normalized_interval[0] <= measures.normalized_interval[1]
    # Among the first 50 draws of random.Random(3) one holds a single node
    # three times (stdlib): that resample has no index, so no interval.
    flat_draws = compare_node_shares((first, second), (0.5, 1.0), 50, random.Random(3))
    assert flat_draws.normalized_interval is None
    assert flat_draws.interval is None


def test_measuring_a_difference_on_the_example_by_hand():
    # Common source nodes a-d (test_common_source_nodes_by_hand), one cell.
    # pwn_to_jwn: g 0.5, 0.25, 0.25, 0.5 (sum 1.5), t 0.5, 0.25, 0.5, 0.25:
    # overlap 0.5625 / 1.5 = 0.375 = the mean of t, so the index is 0.
    # pwn_to_wkt: the Wiktionary copy has the source's snapshots, and each
    # node translates to itself, so t = g and the index is 1. With
    # divisors 0.5 and 1: 0 - 1 = -1; before division -1 too.
    source, target = make_example_languages()
    wiktionary, _, pwn_senses = make_wiktionary_languages()
    to_jwn = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    to_wkt = make_direction(
        "pwn_to_wkt", source, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    measures = measure_difference(
        (to_jwn, to_wkt), ("main_cells", 5), (0.5, 1.0), 20, random.Random(1)
    )
    assert measures.common_source_node_count == 4
    assert measures.preservation_indexes == pytest.approx((0.0, 1.0), abs=1e-12)
    assert measures.normalized_difference == pytest.approx(-1.0, abs=1e-12)
    assert measures.difference == pytest.approx(-1.0, abs=1e-12)


def test_the_graphs_of_the_pairs():
    # jwn_to_pwn: jwn/all then pwn/shared; jwn_to_wkt adds wkt/pwn_shared;
    # the two PWN pairs add no other graph.
    assert list_pair_graphs() == [
        GraphId("jwn", "all", "L1"),
        GraphId("pwn", "shared", "L1"),
        GraphId("wkt", "pwn_shared", "L1"),
    ]
