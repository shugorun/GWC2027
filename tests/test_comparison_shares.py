"""Tests for translation_shares.py, resampling.py and analysis.py of the comparison.

Expected values are worked out by hand in the comments, or come from
invariants (equal batches leave no Monte Carlo error; a unit is resampled
only from its own batches).
"""

import random
from fractions import Fraction

import numpy as np
import pytest

from defgraph.comparison.analysis import (
    SourceShares,
    TargetNone,
    find_grounding_shares,
    find_monte_carlo_errors,
    find_point_shares,
    is_index_defined,
    measure_overlap,
)
from defgraph.comparison.overlap import (
    find_largest_overlap,
    find_overlap,
    find_shuffle_mean,
)
from defgraph.comparison.resampling import (
    find_unit_mean,
    pool_units,
    resample_unit_mean,
)
from defgraph.comparison.translation_shares import (
    find_batch_means,
    find_core_none_batches,
    find_exact_components,
    find_exact_none,
    find_exact_shares,
    find_translation_shares,
    unpack_rows,
)
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node

GRAPH_ID = GraphId("jwn", "all", "L1")


def pack(rows):
    """Pack rows of 0 and 1 as the snapshot files do."""
    return np.packbits(np.array(rows, dtype=np.uint8), axis=1)


def make_pair(first, second):
    """Make a mutual pair: two nodes that define each other."""
    nodes = (Node(first, "n"), Node(second, "n"))
    edges = (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
    return DefinitionGraph(GRAPH_ID, nodes, edges)


# --- snapshots and exact components ------------------------------------------


def test_batch_means_by_hand():
    # Rows 1 0 / 1 1 / 0 0 / 0 1 in two batches: (1, 0.5) and (0, 0.5).
    rows = unpack_rows(pack([[1, 0], [1, 1], [0, 0], [0, 1]]), 2)
    assert rows.tolist() == [[True, False], [True, True], [False, False], [False, True]]
    assert find_batch_means(rows, 2).tolist() == [[1.0, 0.5], [0.0, 0.5]]
    with pytest.raises(ValueError, match="batches"):
        find_batch_means(rows, 3)


def test_core_none_batches_by_hand():
    # Four snapshots of three Core nodes, two batches of two:
    #   {0}, {1}, {}, {0, 1, 2}.
    # Translations {0}: none in snapshots 2, 3 -> batches 0.5, 0.5.
    # {0, 1}: none only in snapshot 3 -> 0, 0.5. {}: always none -> 1, 1.
    # {2}: none in the first three -> 1, 0.5.
    packed = pack([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 1]])
    batches = find_core_none_batches([packed], 3, [[0], [0, 1], [], [2]], 2)
    assert len(batches) == 1
    assert batches[0].tolist() == [[0.5, 0.0, 1.0, 1.0], [0.5, 0.5, 1.0, 0.5]]


def test_exact_none_multiplies_independent_components():
    # Two mutual pairs: each set holds exactly one node of a pair, each with
    # probability 1/2. None of {a}: 1/2. None of {a, c}: 1/2 * 1/2 = 1/4,
    # since the pairs are drawn independently. None of {a, b}: 0. A node in
    # no exact component changes nothing: 1.
    components = find_exact_components([make_pair("a", "b"), make_pair("c", "d")], 8)
    shares = find_exact_shares(components)
    assert shares[Node("a", "n")] == Fraction(1, 2)
    a, b, c = Node("a", "n"), Node("b", "n"), Node("c", "n")
    elsewhere = Node("z", "n")
    none = find_exact_none(components, [[a], [a, c], [a, b], [elsewhere]])
    assert none == [Fraction(1, 2), Fraction(1, 4), Fraction(0), Fraction(1)]


def test_translation_share_combines_core_and_exact_parts():
    # 1 - 0.5 * 0.5 = 0.75; 1 - 1 * 1 = 0; 1 - 0.2 * 0 = 1.
    core_none = np.array([0.5, 1.0, 0.2])
    exact_none = np.array([0.5, 1.0, 0.0])
    shares = find_translation_shares(core_none, exact_none)
    assert shares.tolist() == pytest.approx([0.75, 0.0, 1.0], abs=1e-12)


# --- resampling ----------------------------------------------------------------


def test_unit_mean_and_pooling():
    first = np.array([[0.0, 1.0], [1.0, 1.0]])
    second = np.array([[0.5, 0.0]])
    pooled = pool_units([first, second])
    assert len(pooled) == 1
    assert pooled[0].tolist() == [[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]]
    # Mean of the three rows: (1.5 / 3, 2 / 3).
    mean = find_unit_mean([first, second]).tolist()
    assert mean == pytest.approx([0.5, 2 / 3], abs=1e-12)


def test_each_unit_is_resampled_from_its_own_batches():
    # Unit A has only batches of 0, unit B only batches of 1. Drawn within
    # each unit, half the rows are always 0 and half 1: the mean is 0.5
    # every time. Pooled, the four rows are drawn from all four, and the
    # mean moves.
    zeros = np.zeros((2, 1))
    ones = np.ones((2, 1))
    generator = random.Random(1)
    within = set()
    pooled = set()
    for _ in range(200):
        within.add(float(resample_unit_mean([zeros, ones], generator)[0]))
        pooled.add(float(resample_unit_mean(pool_units([zeros, ones]), generator)[0]))
    assert within == {0.5}
    assert len(pooled) > 1


# --- one analysis ------------------------------------------------------------------


def make_source_and_target(source_batches, none_batches):
    """Three source nodes: two in the Core (columns 1 and 0), one exact (0.25)."""
    source = SourceShares(
        core_columns=np.array([1, 0, -1]),
        exact_shares=np.array([0.0, 0.0, 0.25]),
        core_units=source_batches,
    )
    target = TargetNone(core_units=none_batches, exact_none=np.array([1.0, 0.5, 1.0]))
    return source, target


def test_point_shares_by_hand():
    # Source Core means (0.4, 0.8): node 0 takes column 1 -> 0.8, node 1
    # column 0 -> 0.4, node 2 its exact 0.25. Target none means (0.5, 0.5,
    # 1.0) times exact (1, 0.5, 1): translation shares 0.5, 0.75, 0.
    source_batches = [np.array([[0.2, 0.6], [0.6, 1.0]])]
    none_batches = [np.array([[0.5, 0.5, 1.0], [0.5, 0.5, 1.0]])]
    source, target = make_source_and_target(source_batches, none_batches)
    grounding, translation = find_point_shares(source, target)
    assert grounding.tolist() == pytest.approx([0.8, 0.4, 0.25], abs=1e-12)
    assert translation.tolist() == pytest.approx([0.5, 0.75, 0.0], abs=1e-12)
    core_means = np.array([0.1, 0.9])
    assert find_grounding_shares(source, core_means).tolist() == pytest.approx(
        [0.9, 0.1, 0.25], abs=1e-12
    )


def test_measures_agree_with_their_formulas():
    grounding = np.array([0.8, 0.4, 0.25])
    translation = np.array([0.5, 0.75, 0.0])
    cells = [[0, 1, 2]]
    measures = measure_overlap(grounding, translation, cells, 200, random.Random(3))
    assert measures.overlap == pytest.approx(
        find_overlap(grounding, translation), abs=1e-12
    )
    mean = find_shuffle_mean(grounding, translation, cells)
    largest = find_largest_overlap(grounding, translation, cells)
    assert measures.preservation_index == pytest.approx(
        (measures.overlap - mean) / (largest - mean), abs=1e-12
    )
    assert measures.overlap_ratio == pytest.approx(measures.overlap / mean, abs=1e-12)
    # 200 shuffles: the p-value is (1 + k) / 201 for some k from 0 to 200.
    assert round(measures.p_value * 201) == pytest.approx(
        measures.p_value * 201, abs=1e-9
    )
    assert measures.chance_percentile is not None


def test_the_index_is_undefined_when_no_shuffle_can_rise():
    # Every node alone in its cell: every shuffle is the observed pairing.
    grounding = np.array([0.8, 0.4])
    translation = np.array([0.5, 0.75])
    assert not is_index_defined(0.5, 0.5)
    assert is_index_defined(0.5, 0.6)
    measures = measure_overlap(grounding, translation, [[0], [1]], 10, random.Random(3))
    assert measures.preservation_index is None
    assert measures.chance_percentile is None
    # Every shuffle reaches the observed overlap: p = (1 + 10) / 11.
    assert measures.p_value == pytest.approx(1.0, abs=1e-12)


def test_equal_batches_leave_no_monte_carlo_error():
    # Every batch is the same, so every resample gives the same measures.
    source_batches = [np.array([[0.2, 0.6]] * 4), np.array([[0.2, 0.6]] * 4)]
    none_batches = [np.array([[0.5, 0.3, 1.0]] * 4)]
    source, target = make_source_and_target(source_batches, none_batches)
    errors = find_monte_carlo_errors(source, target, [[0, 1, 2]], 20, random.Random(5))
    assert errors.preservation_index == pytest.approx(0.0, abs=1e-12)
    assert errors.overlap_ratio == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="at least 2"):
        find_monte_carlo_errors(source, target, [[0, 1, 2]], 1, random.Random(5))


def test_unequal_batches_give_a_monte_carlo_error():
    source_batches = [np.array([[0.2, 0.6], [0.6, 0.1], [0.9, 0.3], [0.1, 0.8]])]
    none_batches = [np.array([[0.5, 0.3, 1.0], [0.1, 0.9, 1.0]] * 2)]
    source, target = make_source_and_target(source_batches, none_batches)
    errors = find_monte_carlo_errors(source, target, [[0, 1, 2]], 50, random.Random(5))
    assert errors.preservation_index is not None
    assert errors.preservation_index > 0
    assert errors.overlap_ratio > 0
    # With each node alone in its cell the index is never defined.
    errors = find_monte_carlo_errors(
        source, target, [[0], [1], [2]], 5, random.Random(5)
    )
    assert errors.preservation_index is None
