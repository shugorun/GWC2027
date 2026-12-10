"""Tests for cell_descriptions.py and 08_describe_comparison_cells.py.

Expected values are worked out by hand in the comments, from the example
of comparison_example.py, or are invariants: the contributions of all
kept nodes, over their grounding shares, are the overlap minus its
shuffle mean; two processes with different hash seeds write the same
bytes.
"""

import math

import numpy as np
import pytest

from comparison_example import make_example_languages
from defgraph.common.file_io import read_tsv
from defgraph.comparison.analysis import find_point_shares
from defgraph.comparison.cell_descriptions import (
    COMPONENT_SIZE_RANGES,
    ContributionGroup,
    describe_cell_sizes,
    find_cell_means,
    find_contribution,
    group_contributions,
    name_components,
    name_size_range,
    place_translations,
)
from defgraph.comparison.cell_descriptions_io import (
    CELL_SIZES_HEADER,
    CONTRIBUTIONS_HEADER,
    GROUP_HEADER,
    format_group,
)
from defgraph.comparison.comparison_io import ANALYSES_HEADER, format_value
from defgraph.comparison.directions import (
    SYNSET_TRANSLATION,
    make_direction,
    prepare_analysis,
)
from defgraph.graph.types import Node
from test_compare_languages import REPOSITORY, compare, run, write_example_dirs

DESCRIBE = REPOSITORY / "scripts" / "comparison" / "08_describe_comparison_cells.py"


def nodes(*lemmas):
    """Return nouns with the given lemmas."""
    return tuple(Node(lemma, "n") for lemma in lemmas)


def test_cell_means_by_hand():
    # Cell [0, 2] holds 1 and 3, mean 2; cell [1, 3] holds 2 and 4, mean 3.
    means = find_cell_means(np.array([1.0, 2.0, 3.0, 4.0]), [[0, 2], [1, 3]])
    assert means.tolist() == pytest.approx([2.0, 3.0, 2.0, 3.0], abs=1e-12)


def test_a_node_with_grounding_share_zero_contributes_plain_zero():
    # 0 * (0.1 - 0.3) is -0.0 in floating point; it must be written as 0.
    contribution = find_contribution(0.0, 0.1, 0.3)
    assert format_value(contribution) == "0.000000"
    assert math.copysign(1.0, contribution) > 0
    # A node with a share keeps its sign: 0.5 * (0.1 - 0.3) = -0.1.
    assert find_contribution(0.5, 0.1, 0.3) == pytest.approx(-0.1, abs=1e-12)


def test_size_ranges_by_hand():
    assert name_size_range(2, COMPONENT_SIZE_RANGES) == "2"
    assert name_size_range(4, COMPONENT_SIZE_RANGES) == "3-5"
    assert name_size_range(50, COMPONENT_SIZE_RANGES) == "6-50"
    assert name_size_range(51, COMPONENT_SIZE_RANGES) == "51+"
    with pytest.raises(ValueError, match="no range holds the size 1"):
        name_size_range(1, COMPONENT_SIZE_RANGES)


def test_components_and_translation_places_by_hand():
    # Source: the Core a, b, c and the pair d, e; f lies on no cycle.
    # Target Core x, y, z; u lies in a pair, w on no cycle.
    source, target = make_example_languages()
    names = name_components(source.graph)
    assert names == {
        Node("a", "n"): "Core",
        Node("b", "n"): "Core",
        Node("c", "n"): "Core",
        Node("d", "n"): "2",
        Node("e", "n"): "2",
    }
    assert place_translations(nodes("x", "y"), target) == "all_in_target_core"
    assert place_translations(nodes("x", "u"), target) == "some_in_target_core"
    assert place_translations(nodes("u"), target) == "none_in_target_core"
    assert place_translations((), target) == "none_in_target_core"


def test_contributions_by_group_by_hand():
    # g a 0.5, b 0.25, c 0.25, d 0.5, e 0.5; t a 0.5, b 0.25, c 0.5,
    # d 0.25, e 0; one cell with mean t 0.3. Contributions: a 0.1,
    # b -0.0125, c 0.05, d -0.025, e -0.15. Core a, b, c: 0.1375; the pair
    # d, e: -0.175. Translations in the target Core: a (x), b (y), d (y):
    # 0.0625; none there: c (u), e (w): -0.1. e is the one node with t 0.
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    prepared = prepare_analysis(direction, "main_cells", 5)
    shares = find_point_shares(prepared.source, prepared.target)
    groups = group_contributions(
        direction, "main_cells", prepared, shares, name_components(source.graph)
    )
    by_key = {}
    for group in groups:
        by_key[(group.grouping, group.group)] = group
    assert by_key[("all", "all")].contribution_sum == pytest.approx(-0.0375, abs=1e-12)
    assert by_key[("source_component", "Core")].contribution_sum == pytest.approx(
        0.1375, abs=1e-12
    )
    pair = by_key[("source_component", "2")]
    assert (pair.node_count, pair.zero_translation_share_count) == (2, 1)
    assert pair.contribution_sum == pytest.approx(-0.175, abs=1e-12)
    in_core = by_key[("translations", "all_in_target_core")]
    assert in_core.node_count == 3
    assert in_core.contribution_sum == pytest.approx(0.0625, abs=1e-12)
    assert by_key[("translations", "none_in_target_core")].contribution_sum == (
        pytest.approx(-0.1, abs=1e-12)
    )
    # Every grouping holds every kept node once (invariant).
    assert by_key[("part_of_speech", "n")].node_count == 5


def test_the_two_coarse_splits_by_hand():
    # The contributions of test_contributions_by_group_by_hand. The Core
    # a, b, c: 0.1375; outside it, d and e: -0.175. A translation in the
    # target Core: a (x), b (y), d (y), all of whose translations lie
    # there: 0.0625; none there: c (u) and e (w): -0.1. c lies in the
    # source Core but has no translation in the target Core, and d the
    # other way round, so the two splits differ.
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    prepared = prepare_analysis(direction, "main_cells", 5)
    shares = find_point_shares(prepared.source, prepared.target)
    groups = group_contributions(
        direction, "main_cells", prepared, shares, name_components(source.graph)
    )
    by_key = {}
    for group in groups:
        by_key[(group.grouping, group.group)] = group
    core = by_key[("source_core_or_outside", "Core")]
    outside = by_key[("source_core_or_outside", "outside_core")]
    assert (core.node_count, outside.node_count) == (3, 2)
    assert core.contribution_sum == pytest.approx(0.1375, abs=1e-12)
    assert outside.contribution_sum == pytest.approx(-0.175, abs=1e-12)
    in_core = by_key[("target_core_or_outside", "any_in_target_core")]
    none_there = by_key[("target_core_or_outside", "none_in_target_core")]
    assert (in_core.node_count, none_there.node_count) == (3, 2)
    assert in_core.contribution_sum == pytest.approx(0.0625, abs=1e-12)
    assert none_there.contribution_sum == pytest.approx(-0.1, abs=1e-12)
    groupings = []
    for group in groups:
        if group.grouping not in groupings:
            groupings.append(group.grouping)
    assert groupings == [
        "all",
        "part_of_speech",
        "source_component",
        "source_component_and_translations",
        "source_core_or_outside",
        "target_core_or_outside",
        "translations",
    ]


def test_a_group_is_written_with_its_shares_and_means_by_hand():
    # 2 of 3 nodes: share 0.666667; grounding shares 0.75 over 2: mean
    # 0.375; their contributions 0.1 over all grounding shares 0.5: 0.2;
    # mean t 0.75 / 2 = 0.375 and mean cell mean 0.8 / 2 = 0.4: excess
    # -0.025.
    group = ContributionGroup(
        grouping="translations",
        group="all_in_target_core",
        node_count=2,
        grounding_share_sum=0.75,
        contribution_sum=0.1,
        translation_share_sum=0.75,
        cell_mean_sum=0.8,
        zero_translation_share_count=1,
    )
    values = dict(zip(GROUP_HEADER, format_group(group, 3, 0.5), strict=True))
    assert values["node_share"] == "0.666667"
    assert values["mean_grounding_share"] == "0.375000"
    assert values["contribution_over_grounding_share_sum"] == "0.200000"
    assert values["mean_excess_translation_share"] == "-0.025000"
    assert values["zero_translation_share_count"] == "1"
    assert CONTRIBUTIONS_HEADER[:3] == ("direction", "analysis", "band_count")
    assert CONTRIBUTIONS_HEADER[3:] == GROUP_HEADER


def test_core_only_counts_only_the_translations_in_the_core():
    # core_only keeps a and b, whose translations x and y lie in the target
    # Core: both are all in it.
    source, target = make_example_languages()
    direction = make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)
    prepared = prepare_analysis(direction, "core_only", 5)
    shares = find_point_shares(prepared.source, prepared.target)
    groups = group_contributions(
        direction, "core_only", prepared, shares, name_components(source.graph)
    )
    places = []
    for group in groups:
        if group.grouping == "translations":
            places.append((group.group, group.node_count))
    assert places == [("all_in_target_core", 2)]


def test_cell_sizes_by_hand():
    # Cells of 1, 3 and 2 nodes; grounding shares 0.1 | 0.2 0.3 0.4 |
    # 0.5 0.5 (sum 2). Median cell 2; the nodes' cells 1, 3, 3, 3, 2, 2:
    # median 2.5; largest 3. The single node holds 0.1 / 2 = 0.05; every
    # cell has at most 3 nodes. By range: 1 node in "1", 5 in "2_3".
    sizes = describe_cell_sizes(
        [[0], [1, 2, 3], [4, 5]], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.5])
    )
    assert (sizes.node_count, sizes.cell_count) == (6, 3)
    assert (sizes.median_cell_size, sizes.median_node_cell_size) == (2.0, 2.5)
    assert sizes.largest_cell_size == 3
    assert sizes.single_node_cell_node_count == 1
    assert sizes.single_node_cell_grounding_share == pytest.approx(0.05, abs=1e-12)
    assert sizes.small_cell_node_count == 6
    assert sizes.small_cell_grounding_share == pytest.approx(1.0, abs=1e-12)
    assert sizes.range_node_shares == pytest.approx(
        (1 / 6, 5 / 6, 0, 0, 0, 0), abs=1e-12
    )
    assert sizes.range_grounding_shares == pytest.approx(
        (0.05, 0.95, 0, 0, 0, 0), abs=1e-12
    )


def test_the_script_gives_the_same_bytes_and_adds_up(tmp_path):
    # 2 directions, 4 analyses of the comparison and 4 cell rules: 16
    # rows of cell sizes. The contributions of all kept nodes over their
    # grounding shares are the overlap minus the shuffle mean of
    # analyses.tsv (invariant, up to the six decimals written).
    processed_dir, results_dir = write_example_dirs(tmp_path)
    compare(processed_dir, results_dir, "0")
    options = ["--comparison", "main_comparison", "--share", "penalty_8"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    share_dir = results_dir / "comparison" / "main_comparison" / "penalty_8"
    contents = []
    for hash_seed in ["0", "12345"]:
        run(DESCRIBE, options, hash_seed)
        contents.append(
            (
                (share_dir / "cells" / "contributions.tsv").read_bytes(),
                (share_dir / "cells" / "cell_sizes.tsv").read_bytes(),
            )
        )
    assert contents[0] == contents[1]
    sizes = read_tsv(share_dir / "cells" / "cell_sizes.tsv", CELL_SIZES_HEADER)
    assert len(sizes) == 16
    rises = {}
    for values in read_tsv(share_dir / "analyses.tsv", ANALYSES_HEADER):
        rises[(values[0], values[1], values[2])] = float(values[9]) - float(values[10])
    checked = 0
    contributions = read_tsv(
        share_dir / "cells" / "contributions.tsv", CONTRIBUTIONS_HEADER
    )
    for values in contributions:
        key = (values[0], values[1], values[2])
        if values[3] == "all" and key in rises:
            assert float(values[8]) == pytest.approx(rises[key], abs=2e-6)
            checked += 1
    assert checked == 8
