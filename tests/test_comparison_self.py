"""Tests for src/defgraph/comparison/self_comparison.py and the batch draws.

The example is the source graph of comparison_example.py with a and b
sharing synset 1, so that a self comparison by synsets has synonyms. Every
expected value is worked out by hand in the comments.
"""

import random

import numpy as np
import pytest

from comparison_example import (
    SOURCE_EDGES,
    SOURCE_ID,
    WIKTIONARY_ID,
    make_graph,
    make_senses,
)
from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    SAME_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    CoreSnapshots,
    make_direction,
    make_language,
    prepare_analysis,
)
from defgraph.comparison.resampling import (
    draw_batch_picks,
    find_picked_mean,
    resample_unit_mean,
)
from defgraph.comparison.self_comparison import (
    SELF_DIRECTION,
    find_self_monte_carlo_error,
    list_self_translation_kinds,
    make_self_direction,
    measure_self_comparison,
    measure_split_halves,
    split_language,
)
from defgraph.graph.types import GraphId, Node

# a and b share synset 1; b also has 2. The others have one synset each.
SHARED_SYNSETS = {"a": [1], "b": [1, 2], "c": [3], "d": [4], "e": [5], "f": [6]}


def make_runs(*runs):
    """Snapshots of the Core a, b, c: one run per list of rows, two rows a batch."""
    packed_runs = []
    for rows in runs:
        packed_runs.append(np.packbits(np.array(rows, dtype=np.uint8), axis=1))
    batches_per_run = len(runs[0]) // 2
    return CoreSnapshots(packed_runs, batches_per_run, is_pooled=False)


def make_shared_language(snapshots):
    """Return the example source with a and b sharing a synset, at penalty 8."""
    graph = make_graph(SOURCE_ID, SOURCE_EDGES)
    return make_language(graph, make_senses(SHARED_SYNSETS), 8, snapshots)


# One run {a}, {a}, {b}, {c} in two batches: grounding shares a 0.5,
# b 0.25, c 0.25; d and e lie in a pair of their own: 0.5 each.
ONE_RUN = make_runs([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_the_rules_of_a_self_comparison():
    assert list_self_translation_kinds(GraphId("jwn", "all", "L1")) == (
        SYNSET_TRANSLATION,
    )
    assert list_self_translation_kinds(GraphId("pwn", "all", "L1")) == (
        SYNSET_TRANSLATION,
        SAME_HEADWORD_TRANSLATION,
    )
    assert list_self_translation_kinds(WIKTIONARY_ID) == (
        PWN_HEADWORD_TRANSLATION,
        SAME_HEADWORD_TRANSLATION,
    )


def test_a_self_comparison_by_synsets_counts_synonyms_by_hand():
    # Translations: a and b share synset 1, so each has both; c, d, e only
    # themselves. Translation shares: a or b lies in 3 of the 4 sets: 0.75
    # for both; c 0.25; d and e 0.5. One cell (part of speech alone):
    # overlap (0.375 + 0.1875 + 0.0625 + 0.25 + 0.25) / 2 = 0.5625; mean
    # = the mean translation share 2.75 / 5 = 0.55; largest: grounding
    # 0.25, 0.25, 0.5, 0.5, 0.5 with translation 0.25, 0.5, 0.5, 0.75, 0.75:
    # (0.0625 + 0.125 + 0.25 + 0.375 + 0.375) / 2 = 0.59375; index
    # 0.0125 / 0.04375 = 2/7.
    direction = make_self_direction(
        make_shared_language(ONE_RUN), SYNSET_TRANSLATION, ()
    )
    assert direction.name == SELF_DIRECTION
    a, b = Node("a", "n"), Node("b", "n")
    assert direction.translations[:2] == ((a, b), (a, b))
    row = measure_self_comparison(
        direction, SYNSET_TRANSLATION, ("pos_only", 1), 2, random.Random(2)
    )
    assert (row.source_node_count, row.cell_count) == (5, 1)
    assert row.measures.overlap == pytest.approx(0.5625, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(0.55, abs=1e-12)
    assert row.measures.largest_overlap == pytest.approx(0.59375, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(2 / 7, abs=1e-12)


def test_a_self_comparison_by_the_same_headword_is_1():
    # Each node's translation share is its grounding share: the overlap is
    # the largest one, so the index is 1 (an invariant).
    direction = make_self_direction(
        make_shared_language(ONE_RUN), SAME_HEADWORD_TRANSLATION, ()
    )
    row = measure_self_comparison(
        direction, SAME_HEADWORD_TRANSLATION, ("main_cells", 5), 2, random.Random(1)
    )
    assert row.measures.preservation_index == pytest.approx(1.0, abs=1e-12)


def test_the_self_monte_carlo_error_draws_once_for_both_sides():
    # Two batches, drawn twice per resample. By hand, when both draws are
    # batch 1 ({a}, {a}): grounding shares a 1, b 0, c 0, d 0.5, e 0.5;
    # translation shares a 1, b 1 (a is its synonym), c 0, d 0.5, e 0.5;
    # overlap 1.5 / 2 = 0.75, mean 3 / 5 = 0.6, largest 1.75 / 2 = 0.875:
    # index 0.15 / 0.275 = 6/11. When each batch is drawn once: the full
    # value 2/7. random.Random(2) draws (0, 0), (0, 1), (0, 1) (stdlib),
    # so the three indexes are 6/11, 2/7, 2/7. Drawing the two sides
    # separately would mix batches and give other values.
    direction = make_self_direction(
        make_shared_language(ONE_RUN), SYNSET_TRANSLATION, ()
    )
    prepared = prepare_analysis(direction, "pos_only", 1)
    error = find_self_monte_carlo_error(
        prepared.source, prepared.target, prepared.cells, 3, random.Random(2)
    )
    expected = float(np.std([6 / 11, 2 / 7, 2 / 7], ddof=1))
    assert error == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="at least 2 resamples"):
        find_self_monte_carlo_error(
            prepared.source, prepared.target, prepared.cells, 1, random.Random(2)
        )


def test_an_index_undefined_in_a_resample_gives_no_error():
    # Both draws batch 2 ({b}, {c}): grounding a 0, b 0.5, c 0.5, d 0.5,
    # e 0.5, and every translation share 0.5 (a or b in 1 of 2 sets, c in
    # 1 of 2, d and e 0.5): no shuffle can rise above the mean, so the
    # index is not defined in that resample. random.Random(0) draws
    # (1, 1) first (stdlib).
    direction = make_self_direction(
        make_shared_language(ONE_RUN), SYNSET_TRANSLATION, ()
    )
    prepared = prepare_analysis(direction, "pos_only", 1)
    generator = random.Random(0)
    assert [generator.randrange(2), generator.randrange(2)] == [1, 1]
    error = find_self_monte_carlo_error(
        prepared.source, prepared.target, prepared.cells, 2, random.Random(0)
    )
    assert error is None


def test_the_draws_and_their_mean_by_hand():
    # Unit 1 rows 10 and 20, unit 2 rows 1, 2 and 3 (one column). Drawing
    # rows (1, 1) and (0, 2, 2) gives (20 + 20 + 1 + 3 + 3) / 5 = 9.4.
    units = [np.array([[10.0], [20.0]]), np.array([[1.0], [2.0], [3.0]])]
    assert find_picked_mean(units, [[1, 1], [0, 2, 2]]).tolist() == [9.4]
    picks = draw_batch_picks(units, random.Random(4))
    unit_sizes = []
    for unit_picks in picks:
        unit_sizes.append(len(unit_picks))
    assert unit_sizes == [2, 3]
    # The same generator state gives the same mean either way (invariant).
    drawn_mean = find_picked_mean(units, picks)
    resampled_mean = resample_unit_mean(units, random.Random(4))
    assert resampled_mean.tolist() == drawn_mean.tolist()
    with pytest.raises(ValueError, match="draws for 2 units"):
        find_picked_mean(units, [[0, 1]])
    with pytest.raises(ValueError, match="rows drawn from a unit of 3"):
        find_picked_mean(units, [[0, 1], [0, 1]])


def test_the_halves_of_the_runs_by_hand():
    # Run 1 is {b}, {c}; run 2 is {a}, {a}. Grounding shares from run 1:
    # a 0, b 0.5, c 0.5, d and e 0.5. Translation shares from run 2: a and
    # b 1 (a lies in both sets), c 0, d and e 0.5. One cell: overlap
    # (0 + 0.5 + 0 + 0.25 + 0.25) / 2 = 0.5; mean 3 / 5 = 0.6; largest:
    # 0, 0.5, 0.5, 0.5, 0.5 with 0, 0.5, 0.5, 1, 1: 1.5 / 2 = 0.75; index
    # -0.1 / 0.15 = -2/3.
    language = make_shared_language(
        make_runs([[0, 1, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 0]])
    )
    first, second = split_language(language, 8)
    assert len(first.snapshots.packed_runs) == 1
    split_direction = make_direction(SELF_DIRECTION, first, second, SYNSET_TRANSLATION)
    measures = measure_split_halves(split_direction, ("pos_only", 1))
    assert measures.overlap == pytest.approx(0.5, abs=1e-12)
    assert measures.largest_overlap == pytest.approx(0.75, abs=1e-12)
    assert measures.preservation_index == pytest.approx(-2 / 3, abs=1e-12)
    # One run cannot be cut into halves; two can (above).
    with pytest.raises(ValueError, match="1 runs cannot be cut"):
        split_language(make_shared_language(ONE_RUN), 8)
