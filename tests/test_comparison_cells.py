"""Tests for src/defgraph/comparison/cells.py and translations.py.

Expected values are worked out by hand in the comments.
"""

import pytest

from defgraph.comparison.cells import (
    find_bands,
    find_cell_keys,
    find_within_cell_rank_correlation,
    group_cells,
    rank_with_ties,
)
from defgraph.comparison.translations import (
    count_senses,
    find_same_headwords,
    find_translations,
    is_same_language,
)
from defgraph.graph.types import GraphId, Node, Sense


def test_bands_by_hand_with_ties():
    # Five values 1, 1, 2, 3, 5. Values below each: 0, 0, 2, 3, 4. With five
    # bands: 5*0//5 = 0, 0, 5*2//5 = 2, 5*3//5 = 3, 5*4//5 = 4 (band 1 is
    # empty). With two bands: 0, 0, 4//5 = 0, 6//5 = 1, 8//5 = 1.
    values = [1, 1, 2, 3, 5]
    assert find_bands(values, 5) == [0, 0, 2, 3, 4]
    assert find_bands(values, 2) == [0, 0, 0, 1, 1]
    # Equal values always share a band, whatever their order.
    assert find_bands([7, 7, 7], 3) == [0, 0, 0]


def test_a_band_boundary_is_crossed_by_one_more_smaller_value():
    # Ten values, five bands: a value with four smaller values is in band
    # 5*4//10 = 2, one with three smaller values in band 5*3//10 = 1.
    values = list(range(10))
    bands = find_bands(values, 5)
    assert bands[4] == 2
    assert bands[3] == 1


def test_bands_refuse_a_band_count_below_one():
    with pytest.raises(ValueError, match="at least 1"):
        find_bands([1, 2], 0)


def test_cell_keys_are_found_per_part_of_speech():
    # Nouns have sense counts 1, 2, 3 and verbs 2, 2. With two bands, the
    # nouns' bands are 0, 2*1//3 = 0, 2*2//3 = 1; the verbs' are 0 and 0:
    # a verb with 2 senses is in band 0 although a noun with 2 is too.
    keys = find_cell_keys(["n", "n", "n", "v", "v"], [[1, 2, 3, 2, 2]], 2)
    assert keys == [("n", 0), ("n", 0), ("n", 1), ("v", 0), ("v", 0)]
    with pytest.raises(ValueError, match="values for"):
        find_cell_keys(["n", "n"], [[1]], 2)


def test_cells_are_sorted_by_band_as_numbers():
    # Band 10 must come after band 2, not between 1 and 2 as text would put it.
    keys = [("n", 10), ("n", 2), ("a", 0), ("n", 2)]
    assert group_cells(keys) == [[2], [1, 3], [0]]


def test_ranks_share_their_mean_on_ties():
    assert rank_with_ties([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


def test_within_cell_rank_correlation_by_hand():
    # Cell A (nodes 0-2): ranks 1, 2, 3 for both values, correlation 1.
    # Cell B (nodes 3-4): first 5, 4 -> ranks 2, 1; second 1, 2 -> ranks
    # 1, 2; correlation -1. Mean weighted by node count:
    # (3 * 1 + 2 * -1) / 5 = 0.2.
    first = [1.0, 2.0, 3.0, 5.0, 4.0]
    second = [10.0, 20.0, 30.0, 1.0, 2.0]
    cells = [[0, 1, 2], [3, 4]]
    correlation = find_within_cell_rank_correlation(first, second, cells)
    assert correlation == pytest.approx(0.2, abs=1e-12)
    # A shift of a whole cell changes no rank inside it.
    shifted = [101.0, 102.0, 103.0, 5.0, 4.0]
    again = find_within_cell_rank_correlation(shifted, second, cells)
    assert again == pytest.approx(0.2, abs=1e-12)


def test_within_cell_rank_correlation_counts_every_node_the_same():
    # Cell A has 6 nodes with correlation 1, cells B, C and D have 2 nodes
    # each with correlation -1. By hand: (6 * 1 + 6 * -1) / 12 = 0. Pooling
    # the centered ranks instead would weight cell A by 6 * 6 * 6 - 6 = 210
    # and each small cell by 2 * 2 * 2 - 2 = 6, giving a large positive value.
    first = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0]
    second = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    cells = [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9], [10, 11]]
    correlation = find_within_cell_rank_correlation(first, second, cells)
    assert correlation == pytest.approx(0.0, abs=1e-12)


def test_within_cell_rank_correlation_with_ties_by_hand():
    # One cell. First 1, 2, 2 -> ranks 1, 2.5, 2.5, centered -1, 0.5, 0.5.
    # Second 1, 2, 3 -> centered -1, 0, 1. Products 1 + 0 + 0.5 = 1.5;
    # squares 1.5 and 2; correlation 1.5 / sqrt(3) = 0.8660254.
    correlation = find_within_cell_rank_correlation(
        [1.0, 2.0, 2.0], [1.0, 2.0, 3.0], [[0, 1, 2]]
    )
    assert correlation == pytest.approx(0.8660254, abs=1e-7)


def test_within_cell_rank_correlation_leaves_out_cells_without_variation():
    # Cell A (nodes 0-2) has correlation 1. In cell B (nodes 3-5) the second
    # value is 7 at every node, so B has no correlation and is left out:
    # the result is cell A's 1, not a value pulled toward 0 by B.
    first = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    second = [1.0, 2.0, 3.0, 7.0, 7.0, 7.0]
    correlation = find_within_cell_rank_correlation(
        first, second, [[0, 1, 2], [3, 4, 5]]
    )
    assert correlation == pytest.approx(1.0, abs=1e-12)


def test_within_cell_rank_correlation_is_none_without_variation():
    # Each node alone in its cell: no rank differs from its cell's mean.
    assert find_within_cell_rank_correlation([1.0, 2.0], [3.0, 4.0], [[0], [1]]) is None
    # One value the same at every node of the only cell: still no correlation.
    assert find_within_cell_rank_correlation([1.0, 2.0], [5.0, 5.0], [[0, 1]]) is None


def test_translations_share_a_synset():
    dog = Node("dog", "n")
    hound = Node("hound", "n")
    bark = Node("bark", "v")
    inu = Node("犬", "n")
    hoeru = Node("吠える", "v")
    source = [
        Sense(dog, "00000001-n"),
        Sense(hound, "00000001-n"),
        Sense(hound, "00000009-n"),
        Sense(bark, "00000002-v"),
    ]
    target = [Sense(inu, "00000001-n"), Sense(hoeru, "00000003-v")]
    translations = find_translations(source, target)
    # bark (v) shares no synset with 吠える (another synset): no translation.
    assert translations == {dog: (inu,), hound: (inu,), bark: ()}
    assert list(translations) == [dog, hound, bark]
    assert count_senses(source) == {dog: 1, hound: 2, bark: 1}


def test_within_one_language_a_translation_is_the_same_headword():
    # By hand: dog is a node of both English graphs, puppy only of the
    # source, and cat only of the target. Wiktionary synset 00000001-n and
    # PWN synset 00000001-n are not matched: their numbers mean nothing alike.
    dog, puppy, cat = Node("dog", "n"), Node("puppy", "n"), Node("cat", "n")
    source = [
        Sense(dog, "00000002-n"),
        Sense(dog, "00000003-n"),
        Sense(puppy, "00000001-n"),
    ]
    target = [Sense(dog, "02084071-n"), Sense(cat, "00000001-n")]
    translations = find_same_headwords(source, target)
    assert translations == {dog: (dog,), puppy: ()}
    assert list(translations) == [dog, puppy]


def test_the_same_language_is_told_by_the_dictionaries():
    pwn = GraphId("pwn", "shared", "L1")
    assert is_same_language(pwn, GraphId("wkt", "pwn_shared", "L1"))
    assert is_same_language(pwn, GraphId("pwn", "all", "L1"))
    assert not is_same_language(pwn, GraphId("jwn", "all", "L1"))
    assert not is_same_language(
        GraphId("wkt", "all", "L1"), GraphId("jwn", "all", "L1")
    )
