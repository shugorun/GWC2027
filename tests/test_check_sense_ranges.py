"""Tests for scripts/comparison/05_check_sense_range.py.

The example of comparison_example.py with its Wiktionary copy and a
pwn/all/L1 graph written here, whose shared synsets agree with
pwn/shared/L1. The grounding shares are estimated first with
scripts/grounding/01_estimate_grounding_shares.py, with short settings. Counts are
worked out by hand, and so is the self comparison of pwn/all/L1 from the
grounding shares of its Core as estimated; the rest is an invariant: two
processes with different hash seeds write the same bytes.
"""

import pytest

from comparison_example import (
    ENGLISH_TARGET_EDGES,
    ENGLISH_TARGET_ID,
    make_graph,
    make_senses,
    write_example_graph,
)
from defgraph.common.file_io import read_tsv
from defgraph.comparison.sense_ranges_io import (
    OUTSIDE_SENSES_HEADER,
    SENSE_RANGE_CHECK_HEADER,
)
from defgraph.grounding.grounding_io import SHARES_HEADER
from test_compare_languages import (
    ESTIMATE,
    REPOSITORY,
    SHORT_CHAINS,
    run,
    write_wiktionary_dirs,
)

CHECK_SENSE_RANGE = REPOSITORY / "scripts" / "comparison" / "05_check_sense_range.py"
# pwn/all/L1: every sense of pwn/shared/L1 (synsets 1-5 of a-e) and more:
# a and d also 11 and 14, e also 15, and g only 16, all outside the
# shared synsets.
PWN_ALL_SYNSETS = {
    "a": [1, 11],
    "b": [2],
    "c": [3],
    "d": [4, 14],
    "e": [5, 15],
    "g": [16],
}
# A pwn/all/L1 with synonyms in its self comparison: the Core a -> b -> c
# -> a, e defining a without lying on a cycle, and the pairs d, g and h, i.
# pwn/shared/L1 has synsets 1-6 on a-f. In pwn/all, a and b share synset
# 1, c and e 15, d and g 16, h and e 18.
SYNONYM_EDGES = [
    ("a", "b"),
    ("b", "c"),
    ("c", "a"),
    ("e", "a"),
    ("d", "g"),
    ("g", "d"),
    ("h", "i"),
    ("i", "h"),
]
SYNONYM_SYNSETS = {
    "a": [1, 2],
    "b": [1],
    "c": [3, 13, 15],
    "d": [4, 14, 16],
    "e": [15, 18],
    "g": [16],
    "h": [17, 18],
    "i": [19],
}
# The shuffle cells of the self comparison of that pwn/all/L1, worked out
# in test_the_source_self_comparison_by_hand.
SYNONYM_SELF_CELLS = {
    ("main_cells", "5"): [["b", "g", "i"], ["a", "h"], ["c", "d"]],
    ("main_cells", "10"): [["b", "g"], ["i"], ["a", "h"], ["c", "d"]],
    ("degrees_held", "3"): [["b", "g", "i"], ["a"], ["h"], ["c", "d"]],
}
SOURCE_SELF_COLUMNS = (
    "source_self_preservation_index",
    "source_self_monte_carlo_error",
    "divided_by_source_self",
    "headword_minus_divided_by_source_self",
)


@pytest.fixture(name="example_dirs", scope="module")
def fixture_example_dirs(tmp_path_factory):
    """Write the four graphs and estimate their grounding shares at penalty 8."""
    processed_dir, results_dir = write_wiktionary_dirs(tmp_path_factory.mktemp("ex"))
    graph = make_graph(ENGLISH_TARGET_ID, ENGLISH_TARGET_EDGES)
    write_example_graph(processed_dir, graph, make_senses(PWN_ALL_SYNSETS))
    options = ["--graph", "pwn/all/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    return processed_dir, results_dir


def read_shares(results_dir, graph_path):
    """Return the grounding share at penalty 8 of each node of a graph, by lemma."""
    path = results_dir / "grounding" / graph_path / "penalty_8" / "shares.tsv"
    shares = {}
    for values in read_tsv(path, SHARES_HEADER):
        shares[values[1]] = float(values[3])
    return shares


def find_index_by_hand(cells):
    """Return the preservation index of cells of (grounding, translation share) pairs.

    As docs/comparison.md §2 defines it: how far the overlap rises above its mean
    over all shuffles, where each node's grounding share meets the mean
    translation share of its cell, as a share of the largest rise, where
    both shares are sorted the same way within each cell. Every overlap is
    divided by the same sum of grounding shares, which cancels.
    """
    rise = 0.0
    largest_rise = 0.0
    for cell in cells:
        grounding_shares = []
        translation_shares = []
        for grounding_share, translation_share in cell:
            grounding_shares.append(grounding_share)
            translation_shares.append(translation_share)
            rise += grounding_share * translation_share
        sorted_pairs = zip(
            sorted(grounding_shares), sorted(translation_shares), strict=True
        )
        for grounding_share, translation_share in sorted_pairs:
            largest_rise += grounding_share * translation_share
        cell_shuffle_mean = sum(grounding_shares) * sum(translation_shares) / len(cell)
        rise -= cell_shuffle_mean
        largest_rise -= cell_shuffle_mean
    return rise / largest_rise


def check(script, dirs, hash_seed):
    """Run one check at penalty 8 with few resamples; return its folder."""
    processed_dir, results_dir = dirs
    options = ["--share", "penalty_8", "--seed", "7", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(script, options, hash_seed)
    return results_dir / "comparison" / "sense_range_check" / "penalty_8"


def test_the_sense_range_check_by_hand(example_dirs):
    # Cycle nodes of pwn/all: the Core a, b, c and the pair d, g. By
    # synsets a-d translate to themselves (g's synset 16 is not shared);
    # by the same headword a-d too: 4 kept either way. a, d and g have a
    # sense outside the shared synsets, g only such; of the kept ones a
    # and d. Only b and c have every sense shared: 2 nodes.
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = check(CHECK_SENSE_RANGE, example_dirs, hash_seed)
        contents.append(
            (
                (out_dir / "sense_range_check.tsv").read_bytes(),
                (out_dir / "outside_senses.tsv").read_bytes(),
            )
        )
    assert contents[0] == contents[1]
    rows = read_tsv(out_dir / "sense_range_check.tsv", SENSE_RANGE_CHECK_HEADER)
    assert len(rows) == 8
    counts = {}
    for values in rows:
        counts[(values[0], values[1], values[2])] = int(values[3])
    assert counts[("main_cells", "5", "all")] == 4
    assert counts[("main_cells", "5", "only_shared_senses")] == 2
    assert counts[("core_only", "5", "only_shared_senses")] == 2
    # No two nodes of pwn/all share a synset, so in its self comparison
    # each node's only translation is itself: its translation share is its
    # grounding share, and the index is 1 on every row (as by the same
    # headword).
    for values in rows:
        row = dict(zip(SENSE_RANGE_CHECK_HEADER, values, strict=True))
        assert row["source_self_preservation_index"] == "1.000000"
    outside = dict(read_tsv(out_dir / "outside_senses.tsv", OUTSIDE_SENSES_HEADER))
    assert outside["cycle_node_count"] == "5"
    assert outside["outside_node_count"] == "3"
    assert outside["only_outside_node_count"] == "1"
    assert outside["kept_node_count"] == "4"
    assert outside["kept_own_headword_count"] == "4"
    assert outside["kept_outside_node_count"] == "2"
    assert (out_dir / "check_sense_range.run.json").exists()


def test_both_rules_are_measured_on_the_nodes_both_keep(tmp_path):
    # A pwn/all/L1 whose Core is a -> b -> c -> d -> a, with e defining a;
    # d has synset 4 and also 1, which a has in pwn/shared/L1. core_only
    # keeps the pwn/all Core nodes with a translation in the pwn/shared
    # Core (a, b, c): by synsets a, b, c and d (through a); by the same
    # headword a, b and c (d of pwn/shared lies outside its Core). Both
    # rules are measured on the 3 nodes both keep, not on 4 and 3; over the
    # shared-sense nodes (b and c, as a and d have senses outside) on 2.
    processed_dir, results_dir = write_wiktionary_dirs(tmp_path)
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("e", "a")]
    synsets = {"a": [1, 11], "b": [2], "c": [3], "d": [4, 1, 14], "e": [5]}
    graph = make_graph(ENGLISH_TARGET_ID, edges)
    write_example_graph(processed_dir, graph, make_senses(synsets))
    options = ["--graph", "pwn/all/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    out_dir = check(CHECK_SENSE_RANGE, (processed_dir, results_dir), "0")
    rows = read_tsv(out_dir / "sense_range_check.tsv", SENSE_RANGE_CHECK_HEADER)
    counts = {}
    for values in rows:
        counts[(values[0], values[2])] = (int(values[3]), int(values[7]))
    assert counts[("core_only", "all")] == (3, 3)
    assert counts[("core_only", "only_shared_senses")] == (2, 2)


def test_the_source_self_comparison_by_hand(tmp_path):
    # The self comparison of pwn/all/L1 (SYNONYM_SYNSETS) over its cycle
    # nodes a-d, g, h and i. Translations: a and b {a, b}, c {c, e}, d and
    # g {d, g}, h {h, e}, i {i}. Each drawn set holds one Core node, one
    # node of each pair and never e (on no cycle). Grounding shares: ga,
    # gb and gc in the Core, 0.5 in the pairs. Translation shares: a and b
    # ga + gb (the sets holding a or b), c gc, d and g 1, h and i 0.5.
    # Sense counts a 2, b 1, c 3, d 3, g 1, h 2, i 1; translation counts
    # 2, but 1 for i. main_cells, 5 bands over 7 nodes: sense counts 1, 2
    # and 3 in bands 0, 5 * 3 // 7 = 2 and 5 * 5 // 7 = 3; translation
    # counts 1 and 2 both in 0 (5 * 1 // 7): cells {b, g, i}, {a, h},
    # {c, d}. 10 bands: translation count 2 in 10 * 1 // 7 = 1, so i leaves
    # b and g. degrees_held, 3 bands: sense counts in bands 0, 1, 2,
    # translation counts in 0, and only a has in-degree 2 (from c and e),
    # in band 3 * 6 // 7 = 2, so it leaves h. core_only: a, b and c with
    # sense counts 2, 1 and 3 each in a cell of its own, so no shuffle
    # moves a share and the index is not defined.
    processed_dir, results_dir = write_wiktionary_dirs(tmp_path)
    graph = make_graph(ENGLISH_TARGET_ID, SYNONYM_EDGES)
    write_example_graph(processed_dir, graph, make_senses(SYNONYM_SYNSETS))
    options = ["--graph", "pwn/all/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    out_dir = check(CHECK_SENSE_RANGE, (processed_dir, results_dir), "0")
    shares = read_shares(results_dir, "pwn/all/L1")
    a_or_b_share = shares["a"] + shares["b"]
    pairs_by_lemma = {
        "a": (shares["a"], a_or_b_share),
        "b": (shares["b"], a_or_b_share),
        "c": (shares["c"], shares["c"]),
        "d": (0.5, 1.0),
        "g": (0.5, 1.0),
        "h": (0.5, 0.5),
        "i": (0.5, 0.5),
    }
    rows = {}
    for values in read_tsv(out_dir / "sense_range_check.tsv", SENSE_RANGE_CHECK_HEADER):
        row = dict(zip(SENSE_RANGE_CHECK_HEADER, values, strict=True))
        rows[(row["analysis"], row["band_count"], row["source_nodes"])] = row
    # Both rules keep a-d. In each analysis but core_only, c and d share a
    # cell and the others have one each; c's shares (in pwn/all and in
    # pwn/shared, its only translation) lie below d's 0.5, so the index by
    # synsets is 1. Over a and b alone it is not defined. pwn/shared/L1 has
    # no synonyms, so its own index is 1, unlike pwn/all/L1's.
    assert shares["c"] < 0.5
    assert read_shares(results_dir, "pwn/shared/L1")["c"] < 0.5
    for (analysis, band_count), lemma_cells in SYNONYM_SELF_CELLS.items():
        cells = []
        for lemmas in lemma_cells:
            cells.append([pairs_by_lemma[lemma] for lemma in lemmas])
        expected = find_index_by_hand(cells)
        for source_nodes in ("all", "only_shared_senses"):
            row = rows[(analysis, band_count, source_nodes)]
            source_self = float(row["source_self_preservation_index"])
            assert source_self == pytest.approx(expected, abs=1e-5)
            assert row["target_self_preservation_index"] == "1.000000"
        row = rows[(analysis, band_count, "all")]
        assert row["synset_preservation_index"] == "1.000000"
        assert row["headword_preservation_index"] == "1.000000"
        divided = float(row["divided_by_source_self"])
        assert divided == pytest.approx(1 / expected, abs=1e-5)
        headword_minus = float(row["headword_minus_divided_by_source_self"])
        assert headword_minus == pytest.approx(1 - 1 / expected, abs=1e-5)
        row = rows[(analysis, band_count, "only_shared_senses")]
        assert row["divided_by_source_self"] == "undefined"
    for source_nodes in ("all", "only_shared_senses"):
        row = rows[("core_only", "5", source_nodes)]
        for column in SOURCE_SELF_COLUMNS:
            assert row[column] == "undefined"
