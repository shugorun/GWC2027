"""Tests for src/defgraph/comparison/sense_ranges.py.

Every expected value is worked out by hand in the comments, from small
lists of senses and from the examples of comparison_example.py.
"""

import random

import pytest

from comparison_example import (
    make_english_example_languages,
    make_example_languages,
    make_senses,
)
from defgraph.comparison.directions import (
    SYNSET_TRANSLATION,
    make_direction,
    prepare_analysis,
)
from defgraph.comparison.self_comparison import (
    find_self_monte_carlo_error,
    make_self_direction,
)
from defgraph.comparison.sense_ranges import (
    count_outside_senses,
    find_kept_nodes,
    find_outside_nodes,
    find_synsets,
    measure_restricted,
)
from defgraph.graph.types import Node


def nodes(*lemmas):
    """Return nouns with the given lemmas."""
    return frozenset(Node(lemma, "n") for lemma in lemmas)


def test_where_the_senses_lie_by_hand():
    # Shared synsets 1 and 2. a has 1 and 11 (both sides), b only 2
    # (inside), c only 13 (outside).
    shared = find_synsets(make_senses({"x": [1], "y": [2]}))
    assert shared == frozenset({"00000001-n", "00000002-n"})
    outside, inside = find_outside_nodes(
        make_senses({"a": [1, 11], "b": [2], "c": [13]}), shared
    )
    assert outside == nodes("a", "c")
    assert inside == nodes("a", "b")


def test_kept_nodes_by_hand():
    # The example's pwn_to_jwn keeps a-e; core_only only a and b (c's u
    # lies outside the JWN Core).
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    assert find_kept_nodes(direction, "main_cells") == nodes("a", "b", "c", "d", "e")
    assert find_kept_nodes(direction, "core_only") == nodes("a", "b")


def test_a_restricted_analysis_by_hand():
    # a, b, d of the example (test_main_analysis_by_hand): g 0.5, 0.25,
    # 0.5 (sum 1.25), t 0.5, 0.25, 0.25; one cell. Overlap (0.25 + 0.0625
    # + 0.125) / 1.25 = 0.35; mean = mean t = 1/3; largest: g 0.25, 0.5,
    # 0.5 with t 0.25, 0.25, 0.5: 0.4375 / 1.25 = 0.35: index 1.
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    restricted = measure_restricted(
        direction, ("pos_only", 1), nodes("a", "b", "d"), 5, random.Random(1)
    )
    assert (restricted.source_node_count, restricted.cell_count) == (3, 1)
    assert restricted.measures.overlap == pytest.approx(0.35, abs=1e-12)
    assert restricted.measures.shuffle_mean == pytest.approx(1 / 3, abs=1e-12)
    assert restricted.measures.preservation_index == pytest.approx(1.0, abs=1e-12)


def test_a_restricted_self_comparison_draws_once_for_both_sides():
    # For a self comparison the error is that of
    # find_self_monte_carlo_error with the same generator (invariant).
    source, _ = make_example_languages()
    itself = make_self_direction(source, SYNSET_TRANSLATION, ())
    allowed = nodes("a", "b", "c", "d")
    restricted = measure_restricted(
        itself, ("pos_only", 1), allowed, 5, random.Random(4)
    )
    prepared = prepare_analysis(itself, "pos_only", 1, allowed)
    expected = find_self_monte_carlo_error(
        prepared.source, prepared.target, prepared.cells, 5, random.Random(4)
    )
    assert restricted.monte_carlo_error == expected


def test_counting_outside_senses_by_hand():
    # The English variant read backwards: pwn/all (a 11, b 12, c 13, d 14,
    # e 15, g 1) to pwn/shared (a 1 to f 6), by synsets. Shared synsets
    # 1-6, so a, b, c, d (and e) have senses outside and g one inside.
    # Cycle nodes of pwn/all: the Core a, b, c and the pair d, g (5); e
    # lies on no cycle. Only g has a translation (a, by synset 1), which is
    # not its own headword. Shares: a 0.5, b 0.25, c 0.25 ({a}, {b}, {c},
    # {a}), d and g 0.5: the outside nodes hold 1.5 of 2.
    shared_graph, all_graph = make_english_example_languages()
    direction = make_direction(
        "all_to_shared", all_graph, shared_graph, SYNSET_TRANSLATION
    )
    outside, inside = find_outside_nodes(
        all_graph.senses, find_synsets(shared_graph.senses)
    )
    counts = count_outside_senses(direction, outside, inside)
    assert counts.cycle_node_count == 5
    assert counts.outside_node_count == 4
    assert counts.only_outside_node_count == 4
    assert counts.kept_node_count == 1
    assert counts.kept_own_headword_count == 0
    assert counts.kept_outside_node_count == 0
    assert counts.kept_outside_grounding_share == pytest.approx(0.0, abs=1e-12)
    assert counts.outside_grounding_share == pytest.approx(0.75, abs=1e-12)
