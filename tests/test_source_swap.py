"""Tests for source_swap.py and scripts/comparison/07_measure_source_swap.py.

The example of comparison_example.py, with the Wiktionary graph of
test_check_english_nodes.py: nodes a, b, d and e, the cycle
a -> b -> d -> a and e defining a, each with a synset of its own. Through
the PWN synsets of the same headword, Wiktionary's a, b and d translate as
PWN's do. Node sets, indexes and shares are worked out by hand in the
comments; the script's outputs are checked against hand counts, self
comparison indexes chosen by hand, and two processes with different hash
seeds.
"""

import random
import shutil
import subprocess

import numpy as np
import pytest

from comparison_example import (
    WIKTIONARY_ID,
    make_example_languages,
    make_graph,
    make_senses,
    make_snapshots,
    write_example_graph,
)
from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.comparison.differences import NO_DIVISORS
from defgraph.comparison.directions import (
    PWN_HEADWORD_TRANSLATION,
    RunCounts,
    make_direction,
    make_language,
)
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_FILE,
    SELF_COMPARISON_HEADER,
    get_self_comparison_dir,
)
from defgraph.comparison.source_swap import (
    BOTH_SENSE_COUNTS,
    PWN_SENSE_COUNT,
    TRANSLATION_SHARE_TOLERANCE,
    WKT_SENSE_COUNT,
    SwapGenerators,
    SwapMeasures,
    SwapRow,
    SwapShares,
    check_same_cell_parts,
    check_same_translation,
    find_difference_interval,
    find_reproduced_share,
    find_reproduced_share_interval,
    find_swap_nodes,
    make_swap_directions,
    make_swap_shares,
    measure_source_swap,
    number_swap_cells,
)
from defgraph.comparison.source_swap_io import SOURCE_SWAP_HEADER, write_source_swap
from defgraph.graph.types import GraphId, Node
from test_check_english_nodes import WIKTIONARY_EDGES, WIKTIONARY_SYNSETS
from test_compare_languages import (
    ESTIMATE,
    REPOSITORY,
    SHORT_CHAINS,
    run,
    write_example_dirs,
)
from test_compare_with_itself import compare_with_itself

MEASURE = REPOSITORY / "scripts" / "comparison" / "07_measure_source_swap.py"
# Wiktionary Core a, b, d: snapshots {a}, {b} and {b}, {d} in two batches:
# batch shares (0.5, 0.5, 0) and (0, 0.5, 0.5); shares a 0.25, b 0.5,
# d 0.25.
WIKTIONARY_ROWS = [[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]]
FEW_RUNS = RunCounts(shuffle_count=20, resample_count=5)
JWN_ID = GraphId("jwn", "all", "L1")
PWN_ID = GraphId("pwn", "shared", "L1")
# Each normalized column, after the column it divides.
DIVIDED_COLUMNS = (
    ("pwn_preservation_index", "pwn_normalized_preservation_index"),
    ("wkt_preservation_index", "wkt_normalized_preservation_index"),
    ("difference", "normalized_difference"),
    ("difference_low", "normalized_difference_low"),
    ("difference_high", "normalized_difference_high"),
)


def nodes(*lemmas):
    """Return the nouns with the given lemmas, in order."""
    return tuple(Node(lemma, "n") for lemma in lemmas)


def make_languages():
    """Return PWN, JWN and Wiktionary of the example at size penalty 8."""
    pwn, jwn = make_example_languages()
    graph = make_graph(WIKTIONARY_ID, WIKTIONARY_EDGES)
    senses = make_senses(WIKTIONARY_SYNSETS)
    wiktionary = make_language(graph, senses, 8, make_snapshots(WIKTIONARY_ROWS))
    return pwn, jwn, wiktionary


def make_generators():
    """Return generators with fixed seeds."""
    return SwapGenerators(random.Random(1), random.Random(2), random.Random(3))


def test_the_common_source_nodes_by_hand():
    # PWN's cycle nodes are a, b, c (the Core) and d, e (a mutual pair),
    # all with a translation in JWN (a x, b y, c u, d y, e w). Wiktionary's
    # cycle nodes are a, b, d. In common: a, b, d; c is no Wiktionary node,
    # and Wiktionary's e lies on no cycle. In the Cores: PWN a, b, c and
    # Wiktionary a, b, d, whose translations x and y lie in the JWN Core.
    # Into PWN itself every node translates to itself.
    directions = make_swap_directions(*make_languages())
    assert find_swap_nodes(directions["jwn"], "main_cells") == nodes("a", "b", "d")
    assert find_swap_nodes(directions["jwn"], "core_only") == nodes("a", "b")
    assert find_swap_nodes(directions["pwn"], "main_cells") == nodes("a", "b", "d")
    assert find_swap_nodes(directions["pwn"], "core_only") == nodes("a", "b")


def test_directions_with_no_common_source_node_are_refused():
    # A Wiktionary graph whose only cycle is d <-> e: its Core d, e has no
    # node in PWN's Core a, b, c, so the Core analysis keeps no node in
    # common, while the whole graph keeps d and e (translations y and w).
    pwn, jwn, _ = make_languages()
    graph = make_graph(WIKTIONARY_ID, [("d", "e"), ("e", "d")])
    senses = make_senses({"d": [104], "e": [105]})
    snapshots = make_snapshots([[1, 0], [0, 1], [1, 0], [0, 1]])
    wiktionary = make_language(graph, senses, 8, snapshots)
    directions = make_swap_directions(pwn, jwn, wiktionary)["jwn"]
    assert find_swap_nodes(directions, "main_cells") == nodes("d", "e")
    with pytest.raises(ValueError, match="share no source node"):
        find_swap_nodes(directions, "core_only")


def test_directions_into_two_targets_are_refused():
    directions = make_swap_directions(*make_languages())
    mixed = (directions["jwn"][0], directions["pwn"][1])
    with pytest.raises(ValueError, match="have different targets"):
        find_swap_nodes(mixed, "main_cells")


def test_the_swap_into_jwn_by_hand():
    # a, b, d: PWN shares 0.5, 0.25 and 0.5 (d in a mutual pair),
    # Wiktionary's 0.25, 0.5, 0.25; translation shares from the JWN Core
    # (x 0.5, y 0.25): a 0.5, b 0.25, d 0.25. Every value held is 1, so
    # there is one cell, and the shuffle mean is the mean translation
    # share, 1/3.
    # PWN: overlap (0.25 + 0.0625 + 0.125) / 1.25 = 0.35, which is also the
    # largest overlap: index 1.
    # Wiktionary: overlap 0.125 + 0.125 + 0.0625 = 0.3125, largest
    # 0.0625 + 0.0625 + 0.25 = 0.375: index (0.3125 - 1/3) / (0.375 - 1/3)
    # = -0.5. Difference 1.5, reproduced share -0.5.
    # Divided by a self index of 0.5 (chosen by hand, not 1, so that an
    # index left undivided shows): 2 and -1, normalized difference 3.
    directions = make_swap_directions(*make_languages())["jwn"]
    shares = make_swap_shares(
        directions, ("main_cells", 5), find_swap_nodes(directions, "main_cells")
    )
    assert shares.translation_shares == pytest.approx([0.5, 0.25, 0.25], abs=1e-12)
    measures = measure_source_swap(
        shares, BOTH_SENSE_COUNTS, FEW_RUNS, make_generators(), 0.5
    )
    assert measures.common_source_node_count == 3
    assert measures.cell_count == 1
    assert measures.preservation_indexes == pytest.approx((1.0, -0.5), abs=1e-12)
    assert measures.difference == pytest.approx(1.5, abs=1e-12)
    assert measures.reproduced_share == pytest.approx(-0.5, abs=1e-12)
    assert measures.self_index == pytest.approx(0.5, abs=1e-12)
    assert measures.normalized_indexes == pytest.approx((2.0, -1.0), abs=1e-12)
    assert measures.normalized_difference == pytest.approx(3.0, abs=1e-12)
    for p_value in measures.p_values:
        assert 0 < p_value <= 1


def test_the_swap_into_pwn_itself_by_hand():
    # Into PWN each of a, b, d translates to itself alone, so the
    # translation shares are PWN's grounding shares 0.5, 0.25, 0.5 and
    # PWN's index is 1. Wiktionary: overlap 0.125 * 3 = 0.375, shuffle
    # mean 1.25 / 3, largest 0.0625 + 0.125 + 0.25 = 0.4375: index
    # (0.375 - 1.25/3) / (0.4375 - 1.25/3) = -2. Divided by a self index of
    # 0.8: 1.25 and -2.5, normalized difference 3.75; the reproduced share
    # -2.5 / 1.25 = -2 stays as before division.
    directions = make_swap_directions(*make_languages())["pwn"]
    shares = make_swap_shares(
        directions, ("main_cells", 5), find_swap_nodes(directions, "main_cells")
    )
    assert shares.translation_shares == pytest.approx([0.5, 0.25, 0.5], abs=1e-12)
    measures = measure_source_swap(
        shares, PWN_SENSE_COUNT, FEW_RUNS, make_generators(), 0.8
    )
    assert measures.preservation_indexes == pytest.approx((1.0, -2.0), abs=1e-12)
    assert measures.reproduced_share == pytest.approx(-2.0, abs=1e-12)
    assert measures.normalized_indexes == pytest.approx((1.25, -2.5), abs=1e-12)
    assert measures.normalized_difference == pytest.approx(3.75, abs=1e-12)


def test_an_undefined_self_index_leaves_only_the_normalized_values_undefined():
    # The swap into JWN above, with a self index that is not defined: the
    # values before division stay (indexes 1 and -0.5), the normalized
    # ones are not defined.
    directions = make_swap_directions(*make_languages())["jwn"]
    shares = make_swap_shares(
        directions, ("main_cells", 5), find_swap_nodes(directions, "main_cells")
    )
    measures = measure_source_swap(
        shares, BOTH_SENSE_COUNTS, FEW_RUNS, make_generators(), None
    )
    assert measures.preservation_indexes == pytest.approx((1.0, -0.5), abs=1e-12)
    assert measures.self_index is None
    assert measures.normalized_indexes == (None, None)
    assert measures.normalized_difference is None
    assert measures.normalized_difference_interval is None


def test_a_self_index_of_zero_or_below_is_refused():
    # 0.5 divides (test_the_swap_into_jwn_by_hand); 0 and below do not.
    directions = make_swap_directions(*make_languages())["jwn"]
    shares = make_swap_shares(
        directions, ("main_cells", 5), find_swap_nodes(directions, "main_cells")
    )
    for self_index in (0.0, -0.5):
        with pytest.raises(ValueError, match="cannot divide"):
            measure_source_swap(
                shares, BOTH_SENSE_COUNTS, FEW_RUNS, make_generators(), self_index
            )


def test_the_intervals_by_hand():
    # Three resamples with index pairs (0.5, 0.1), (0.3, 0.2), (0.6, 0.0).
    # Differences 0.4, 0.1, 0.6, sorted 0.1, 0.4, 0.6: the 2.5th percentile
    # lies 0.025 * 2 = 0.05 of the way from 0.1 to 0.4, 0.115; the 97.5th
    # 1.95, 0.95 of the way from 0.4 to 0.6, 0.59. Each index over 0.5
    # doubles every difference: 0.23 and 1.18. Reproduced shares 0.2, 2/3
    # and 0, sorted 0, 0.2, 2/3: 0.01 and 0.2 + 0.95 * (2/3 - 0.2).
    index_pairs = [(0.5, 0.1), (0.3, 0.2), (0.6, 0.0)]
    assert find_difference_interval(index_pairs, NO_DIVISORS) == pytest.approx(
        (0.115, 0.59), abs=1e-12
    )
    assert find_difference_interval(index_pairs, (0.5, 0.5)) == pytest.approx(
        (0.23, 1.18), abs=1e-12
    )
    assert find_reproduced_share_interval(index_pairs) == pytest.approx(
        (0.01, 0.2 + 0.95 * (2 / 3 - 0.2)), abs=1e-12
    )
    # An index not defined in one resample leaves no interval.
    undefined_pairs = [*index_pairs, (None, 0.1)]
    assert find_difference_interval(undefined_pairs, (0.5, 0.5)) is None


def test_translations_that_differ_are_refused():
    # Lending Wiktionary other PWN senses, d in synset 1 instead of 4,
    # makes its translation x (share 0.5) where PWN's d has y (0.25).
    pwn, jwn, wiktionary = make_languages()
    other_senses = make_senses({"a": [1], "b": [2], "d": [1], "e": [5]})
    wkt_to_jwn = make_direction(
        "wkt_to_jwn", wiktionary, jwn, PWN_HEADWORD_TRANSLATION, other_senses
    )
    directions = (make_swap_directions(pwn, jwn, wiktionary)["jwn"][0], wkt_to_jwn)
    with pytest.raises(ValueError, match=r"translation shares of .* differ by 0\.25"):
        make_swap_shares(directions, ("main_cells", 5), nodes("a", "b", "d"))


def test_translation_shares_must_agree_to_the_tolerance():
    check_same_translation(Node("a", "n"), 0.25, 0.25 + 1e-13)
    # A gap of exactly the tolerance is still accepted.
    check_same_translation(Node("a", "n"), 0.0, TRANSLATION_SHARE_TOLERANCE)
    with pytest.raises(ValueError, match="differ by"):
        check_same_translation(Node("a", "n"), 0.25, 0.25 + 1e-9)


def test_cell_keys_may_differ_only_in_the_sense_band():
    node = Node("a", "n")
    check_same_cell_parts(node, ("n", 0, 1), ("n", 3, 1))
    with pytest.raises(ValueError, match="cells of"):
        check_same_cell_parts(node, ("n", 0, 1), ("n", 0, 2))
    with pytest.raises(ValueError, match="cells of"):
        check_same_cell_parts(node, ("n", 0, 1), ("v", 0, 1))


def test_cell_rules_by_hand():
    # PWN sense bands 0, 1, 1 and Wiktionary's 0, 0, 1, one translation
    # band: both counts give three cells, PWN's {1}, {2, 3}, Wiktionary's
    # {1, 2}, {3}. Cells are numbered by their key as text.
    shares = SwapShares(
        nodes=nodes("a", "b", "c"),
        pwn_grounding_shares=np.zeros(3),
        wkt_grounding_shares=np.zeros(3),
        translation_shares=np.zeros(3),
        pwn_cell_keys=(("n", 0, 0), ("n", 1, 0), ("n", 1, 0)),
        wkt_cell_keys=(("n", 0, 0), ("n", 0, 0), ("n", 1, 0)),
    )
    assert number_swap_cells(shares, BOTH_SENSE_COUNTS).tolist() == [0, 1, 2]
    assert number_swap_cells(shares, PWN_SENSE_COUNT).tolist() == [0, 1, 1]
    assert number_swap_cells(shares, WKT_SENSE_COUNT).tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match="unknown cell rule"):
        number_swap_cells(shares, "no_rule")


def test_both_sense_counts_keep_parts_of_speech_apart():
    # A noun and a verb with the same bands lie in two cells.
    shares = SwapShares(
        nodes=(Node("a", "n"), Node("a", "v")),
        pwn_grounding_shares=np.zeros(2),
        wkt_grounding_shares=np.zeros(2),
        translation_shares=np.zeros(2),
        pwn_cell_keys=(("n", 0, 0), ("v", 0, 0)),
        wkt_cell_keys=(("n", 0, 0), ("v", 0, 0)),
    )
    assert number_swap_cells(shares, BOTH_SENSE_COUNTS).tolist() == [0, 1]


def test_cell_keys_of_another_length_are_refused():
    shares = SwapShares(
        nodes=nodes("a", "b"),
        pwn_grounding_shares=np.zeros(2),
        wkt_grounding_shares=np.zeros(2),
        translation_shares=np.zeros(2),
        pwn_cell_keys=(("n", 0, 0), ("n", 0, 0)),
        wkt_cell_keys=(("n", 0, 0),),
    )
    with pytest.raises(ValueError, match="shorter"):
        number_swap_cells(shares, WKT_SENSE_COUNT)


def test_each_value_goes_to_its_column(tmp_path):
    # Every value differs, so a value written to another column shows; a
    # value that is not defined is written "undefined".
    measures = SwapMeasures(
        common_source_node_count=3,
        cell_count=1,
        preservation_indexes=(0.5, 0.25),
        p_values=(0.01, 0.2),
        difference=0.25,
        difference_interval=(0.1, 0.4),
        reproduced_share=0.5,
        reproduced_share_interval=(0.2, 0.8),
        self_index=0.9,
        normalized_indexes=(0.7, 0.3),
        normalized_difference=0.35,
        normalized_difference_interval=(0.15, 0.45),
    )
    undefined = SwapMeasures(
        common_source_node_count=3,
        cell_count=1,
        preservation_indexes=(None, 0.1),
        p_values=(0.5, 0.6),
        difference=None,
        difference_interval=None,
        reproduced_share=None,
        reproduced_share_interval=None,
        self_index=None,
        normalized_indexes=(None, None),
        normalized_difference=None,
        normalized_difference_interval=None,
    )
    rows = [
        SwapRow("jwn", "main_cells", 5, BOTH_SENSE_COUNTS, measures),
        SwapRow("pwn", "core_only", 5, WKT_SENSE_COUNT, undefined),
    ]
    path = write_source_swap(tmp_path / "out", rows)
    written = read_tsv(path, SOURCE_SWAP_HEADER)
    assert written[0] == [
        "jwn", "main_cells", "5", "both_sense_counts", "3", "1",
        "0.500000", "0.250000", "0.010000", "0.200000",
        "0.250000", "0.100000", "0.400000",
        "0.500000", "0.200000", "0.800000",
        "0.900000", "0.700000", "0.300000",
        "0.350000", "0.150000", "0.450000",
    ]  # fmt: skip
    assert written[1][6:] == [
        "undefined", "0.100000", "0.500000", "0.600000",
        "undefined", "undefined", "undefined",
        "undefined", "undefined", "undefined",
        "undefined", "undefined", "undefined",
        "undefined", "undefined", "undefined",
    ]  # fmt: skip


def test_the_reproduced_share_needs_pwn_above_chance():
    assert find_reproduced_share(0.4, 0.1) == pytest.approx(0.25, abs=1e-12)
    assert find_reproduced_share(1e-9, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert find_reproduced_share(0.0, 0.1) is None
    assert find_reproduced_share(-0.2, 0.1) is None
    assert find_reproduced_share(None, 0.1) is None
    assert find_reproduced_share(0.4, None) is None


@pytest.fixture(name="example_dirs", scope="module")
def fixture_example_dirs(tmp_path_factory):
    """Write the three graphs, their grounding shares and two self comparisons."""
    dirs = write_example_dirs(tmp_path_factory.mktemp("example"))
    processed_dir, results_dir = dirs
    graph = make_graph(WIKTIONARY_ID, WIKTIONARY_EDGES)
    write_example_graph(processed_dir, graph, make_senses(WIKTIONARY_SYNSETS))
    options = ["--graph", "wkt/pwn_shared/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    for graph_path in ("jwn/all/L1", "pwn/shared/L1"):
        compare_with_itself(dirs, graph_path)
    return dirs


def copy_example_dirs(example_dirs, tmp_path):
    """Copy the example's graphs and results, so that a test may change them."""
    copies = []
    for folder in example_dirs:
        copy = tmp_path / folder.name
        shutil.copytree(folder, copy)
        copies.append(copy)
    return copies[0], copies[1]


def write_self_indexes(results_dir, graph_id, indexes_by_kind):
    """Write a self comparison by synsets in five bands with the given indexes.

    The script reads only the rule, the analysis, the bands and the index;
    the other columns hold 0.
    """
    rows = []
    for kind, index in indexes_by_kind.items():
        rows.append(["synset", kind, "5", "0", "0", "0", "0", "0", index, "0"])
    folder = get_self_comparison_dir(results_dir, graph_id, "penalty_8")
    write_tsv(folder / SELF_COMPARISON_FILE, SELF_COMPARISON_HEADER, rows)


def measure(dirs, hash_seed="0"):
    """Run the script at penalty 8 with few shuffles and resamples."""
    processed_dir, results_dir = dirs
    options = ["--share", "penalty_8", "--seed", "7"]
    options += ["--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(MEASURE, options, hash_seed)
    return results_dir / "comparison" / "source_swap" / "penalty_8"


def test_the_script_gives_the_same_bytes_whatever_the_hash_seed(example_dirs):
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = measure(example_dirs, hash_seed)
        contents.append((out_dir / "source_swap.tsv").read_bytes())
    assert contents[0] == contents[1]
    assert (out_dir / "measure_source_swap.run.json").exists()


def test_the_script_rows_by_hand(example_dirs):
    # 2 targets x 2 analyses x 3 cell rules = 12 rows, in that order; the
    # common source nodes are those of test_the_common_source_nodes_by_hand.
    out_dir = measure(example_dirs)
    rows = read_tsv(out_dir / "source_swap.tsv", SOURCE_SWAP_HEADER)
    assert len(rows) == 12
    keys = []
    counts = {}
    for values in rows:
        keys.append((values[0], values[1], values[3]))
        counts[(values[0], values[1])] = values[4]
        assert values[2] == "5"
    assert keys[:3] == [
        ("jwn", "main_cells", "both_sense_counts"),
        ("jwn", "main_cells", "pwn_sense_count"),
        ("jwn", "main_cells", "wkt_sense_count"),
    ]
    assert keys[-1] == ("pwn", "core_only", "wkt_sense_count")
    assert counts == {
        ("jwn", "main_cells"): "3",
        ("jwn", "core_only"): "2",
        ("pwn", "main_cells"): "3",
        ("pwn", "core_only"): "2",
    }
    # Every node of JWN and of PWN has synsets no other node of the same
    # graph has, so in each self comparison a node translates to itself
    # alone and its translation share equals its grounding share: the
    # overlap is the largest overlap and the index is 1. Dividing by 1
    # leaves every value as it is.
    for values in rows:
        row = dict(zip(SOURCE_SWAP_HEADER, values, strict=True))
        assert row["target_self_preservation_index"] == "1.000000"
        for column, normalized_column in DIVIDED_COLUMNS:
            assert row[normalized_column] == row[column]


def test_the_script_divides_by_the_targets_self_comparison(example_dirs, tmp_path):
    # Self comparison indexes chosen by hand for a copy of the example, one
    # per target graph and analysis, so that a divisor taken from the
    # wrong graph or analysis shows; PWN's Core is not defined. Invariant:
    # each normalized value is the value before division over its row's
    # divisor, and not defined where either is not.
    dirs = copy_example_dirs(example_dirs, tmp_path)
    divisor_texts = {
        "jwn": {"main_cells": "0.500000", "core_only": "0.250000"},
        "pwn": {"main_cells": "0.800000", "core_only": "undefined"},
    }
    write_self_indexes(dirs[1], JWN_ID, divisor_texts["jwn"])
    write_self_indexes(dirs[1], PWN_ID, divisor_texts["pwn"])
    out_dir = measure(dirs)
    rows = read_tsv(out_dir / "source_swap.tsv", SOURCE_SWAP_HEADER)
    assert len(rows) == 12
    for values in rows:
        row = dict(zip(SOURCE_SWAP_HEADER, values, strict=True))
        divisor_text = divisor_texts[row["target"]][row["analysis"]]
        assert row["target_self_preservation_index"] == divisor_text
        for column, normalized_column in DIVIDED_COLUMNS:
            assert_divided(row[column], row[normalized_column], divisor_text)


def assert_divided(value_text, normalized_text, divisor_text):
    """Check that a written normalized value is the written value over the divisor."""
    if value_text == "undefined" or divisor_text == "undefined":
        assert normalized_text == "undefined"
        return
    # The value is rounded to six decimals before it is divided here, so
    # the two may lie 0.5e-6 / 0.25 + 0.5e-6 = 2.5e-6 apart.
    expected = float(value_text) / float(divisor_text)
    assert float(normalized_text) == pytest.approx(expected, abs=3e-6)


def test_a_self_comparison_without_the_analysis_stops_the_script(
    example_dirs, tmp_path
):
    # JWN's self comparison holds the main cells but not the Core, which
    # the swap also divides. With both, the script runs (the test above).
    dirs = copy_example_dirs(example_dirs, tmp_path)
    write_self_indexes(dirs[1], JWN_ID, {"main_cells": "0.500000"})
    with pytest.raises(subprocess.CalledProcessError) as error:
        measure(dirs)
    assert "has no ('synset', 'core_only', 5)" in error.value.stderr
