"""Tests for src/defgraph/comparison/overlap.py.

Expected values are worked out by hand in the comments, or found by brute
force: every shuffle of every cell is listed.
"""

import itertools
import random

import numpy as np
import pytest

from defgraph.comparison.overlap import (
    check_cells,
    draw_shuffle_order,
    draw_shuffle_overlaps,
    find_chance_percentile,
    find_largest_overlap,
    find_overlap,
    find_overlap_ratio,
    find_p_value,
    find_preservation_index,
    find_shuffle_mean,
)

GROUNDING = np.array([0.5, 0.1, 0.4, 0.3, 0.2])
TRANSLATION = np.array([1.0, 0.0, 0.5, 0.25, 0.75])
CELLS = [[0, 1, 2], [3, 4]]


def list_shuffle_overlaps(grounding, translation, cells):
    """Return the overlap of every shuffle, each cell's orders all tried."""
    overlaps = []
    cell_orders = [list(itertools.permutations(positions)) for positions in cells]
    for chosen in itertools.product(*cell_orders):
        order = np.zeros(len(grounding), dtype=np.int64)
        for positions, shuffled in zip(cells, chosen, strict=True):
            order[list(positions)] = shuffled
        overlaps.append(float(grounding[order] @ translation) / grounding.sum())
    return overlaps


def test_overlap_by_hand():
    # (0.5*1 + 0 + 0.4*0.5 + 0.3*0.25 + 0.2*0.75) / 1.5 = 0.925 / 1.5.
    assert find_overlap(GROUNDING, TRANSLATION) == pytest.approx(0.925 / 1.5, abs=1e-12)
    with pytest.raises(ValueError, match="add up to 0"):
        find_overlap(np.zeros(2), np.ones(2))


def test_shuffle_mean_and_largest_overlap_match_every_shuffle():
    overlaps = list_shuffle_overlaps(GROUNDING, TRANSLATION, CELLS)
    assert len(overlaps) == 6 * 2
    mean = find_shuffle_mean(GROUNDING, TRANSLATION, CELLS)
    assert mean == pytest.approx(sum(overlaps) / len(overlaps), abs=1e-12)
    largest = find_largest_overlap(GROUNDING, TRANSLATION, CELLS)
    assert largest == pytest.approx(max(overlaps), abs=1e-12)


def test_index_and_ratio_by_hand():
    # Overlap 0.6, mean 0.4, largest 0.9: index 0.2 / 0.5 = 0.4; ratio 1.5.
    assert find_preservation_index(0.6, 0.4, 0.9) == pytest.approx(0.4, abs=1e-12)
    assert find_preservation_index(0.4, 0.4, 0.9) == pytest.approx(0.0, abs=1e-12)
    assert find_preservation_index(0.9, 0.4, 0.9) == pytest.approx(1.0, abs=1e-12)
    assert find_overlap_ratio(0.6, 0.4) == pytest.approx(1.5, abs=1e-12)


def test_index_and_ratio_refuse_undefined_cases():
    with pytest.raises(ValueError, match="no shuffle can rise"):
        find_preservation_index(0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="is 0"):
        find_overlap_ratio(0.0, 0.0)


def test_p_value_counts_shuffles_at_least_the_observed_one():
    # Shuffles 0.1, 0.5, 0.5, 0.7 against 0.5: three reach it, (1 + 3) / 5.
    shuffles = np.array([0.1, 0.5, 0.5, 0.7])
    assert find_p_value(0.5, shuffles) == pytest.approx(0.8, abs=1e-12)
    # A shuffle that ties within rounding still counts; a real gap does not.
    assert find_p_value(0.5 + 1e-14, shuffles) == pytest.approx(0.8, abs=1e-12)
    assert find_p_value(0.6, shuffles) == pytest.approx(0.4, abs=1e-12)


def test_chance_percentile_by_hand():
    # Overlaps 0, 1, ..., 100 with mean 0 and largest 100 give indexes
    # 0, 0.01, ..., 1; their 99th percentile is 0.99.
    shuffles = np.arange(101, dtype=np.float64)
    assert find_chance_percentile(shuffles, 0.0, 100.0) == pytest.approx(
        0.99, abs=1e-12
    )


def test_cells_must_hold_every_node_once():
    check_cells([[0, 2], [1]], 3)
    for bad_cells in ([[0, 1]], [[0, 1], [1, 2]], [[0], [], [1, 2]], [[0, 3], [1, 2]]):
        with pytest.raises(ValueError, match=r"cell|range"):
            check_cells(bad_cells, 3)


def test_shuffles_move_shares_only_within_cells_and_uniformly():
    # Every one of the 3! orders of a three-node cell should come up about
    # 6000 / 6 = 1000 times (binomial standard deviation about 29; the test
    # allows 150). Node 3, alone in its cell, never moves.
    generator = random.Random(4)
    counts = {}
    for _ in range(6000):
        order = draw_shuffle_order([[0, 1, 2], [3]], 4, generator)
        assert order[3] == 3
        key = tuple(order[:3].tolist())
        counts[key] = counts.get(key, 0) + 1
    assert sorted(counts) == sorted(itertools.permutations([0, 1, 2]))
    for count in counts.values():
        assert abs(count - 1000) < 150


def test_drawn_shuffle_overlaps_lie_among_the_listed_ones():
    listed = list_shuffle_overlaps(GROUNDING, TRANSLATION, CELLS)
    drawn = draw_shuffle_overlaps(GROUNDING, TRANSLATION, CELLS, 50, random.Random(2))
    assert len(drawn) == 50
    for overlap in drawn.tolist():
        assert min(abs(overlap - value) for value in listed) < 1e-12
