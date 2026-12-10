"""Tests for the scripts 03_normalize_comparisons.py and 04_compare_differences.py.

The example of comparison_example.py with its Wiktionary copy: grounding
shares, comparisons and self comparisons are made first by the scripts
that make them, with short settings. Counts are worked out by hand from
the example; the rest are invariants (a normalized index is the index
divided by its divisor; two processes with different hash seeds write the
same bytes).
"""

import shutil
import subprocess

import pytest

from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.comparison.normalization_io import (
    DIFFERENCES_HEADER,
    NORMALIZED_HEADER,
    P_VALUES_HEADER,
    PAIR_CONTRIBUTIONS_HEADER,
)
from defgraph.comparison.self_comparison_io import SELF_COMPARISON_HEADER
from test_compare_languages import (
    COMPARE,
    REPOSITORY,
    read_counts,
    run,
    write_wiktionary_dirs,
)
from test_compare_with_itself import compare_with_itself

NORMALIZE = REPOSITORY / "scripts" / "comparison" / "03_normalize_comparisons.py"
DIFFERENCES = REPOSITORY / "scripts" / "comparison" / "04_compare_differences.py"
# Few shuffles of each p-value, to keep the test short.
SHUFFLE_COUNT = 20
COMPARISONS = [
    "main_comparison",
    "wiktionary_jwn",
    "wiktionary_shared",
    "wiktionary_shared_synsets",
]


@pytest.fixture(name="example_dirs", scope="module")
def fixture_example_dirs(tmp_path_factory):
    """Make every input of the two scripts for the example, at penalty 8."""
    dirs = write_wiktionary_dirs(tmp_path_factory.mktemp("example"))
    processed_dir, results_dir = dirs
    for comparison in COMPARISONS:
        options = ["--comparison", comparison, "--share", "penalty_8"]
        options += ["--seed", "7", "--shuffle-count", "20", "--resample-count", "5"]
        options += ["--processed-dir", str(processed_dir)]
        options += ["--results-dir", str(results_dir)]
        run(COMPARE, options)
    # The cell rules of the main comparison, which 03_normalize_comparisons.py
    # reads beside its own analyses.
    options = ["--comparison", "main_comparison", "--share", "penalty_8"]
    options += ["--analyses", "cell_rules", "--seed", "7"]
    options += ["--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(COMPARE, options)
    for graph_path in ("pwn/shared/L1", "jwn/all/L1", "wkt/pwn_shared/L1"):
        compare_with_itself(dirs, graph_path)
    return dirs


def normalize(results_dir, comparisons, hash_seed="0", cell_rules=("main_comparison",)):
    """Normalize the given comparisons at penalty 8, with the main cell rules."""
    options = ["--share", "penalty_8", "--comparisons", *comparisons]
    options += ["--cell-rules", *cell_rules]
    options += ["--results-dir", str(results_dir)]
    run(NORMALIZE, options, hash_seed)
    return results_dir / "comparison" / "normalized" / "penalty_8"


def test_normalized_indexes_divide_by_the_self_comparisons(example_dirs):
    # 4 comparisons, 2 directions, 4 analyses each, and the 4 cell rules
    # of the main comparison in both directions: 32 + 8 = 40 rows. By the
    # same headword (wiktionary_shared) the divisor is 1 and the normalized
    # index is the index; elsewhere it is the index over the target's self
    # comparison (an invariant, up to the six decimals written). Two
    # processes with different hash seeds write the same bytes.
    _, results_dir = example_dirs
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = normalize(results_dir, COMPARISONS, hash_seed)
        contents.append((out_dir / "normalized.tsv").read_bytes())
    assert contents[0] == contents[1]
    rows = read_tsv(out_dir / "normalized.tsv", NORMALIZED_HEADER)
    assert len(rows) == 40
    cell_rule_rows = []
    for values in rows:
        if values[0] == "main_comparison" and values[2] in ("pos_only", "no_cells"):
            cell_rule_rows.append(values[1])
    assert sorted(cell_rule_rows) == ["jwn_to_pwn"] * 2 + ["pwn_to_jwn"] * 2
    checked = 0
    for values in rows:
        if values[5] == "undefined" or values[7] == "undefined":
            continue
        index, divisor, normalized = (
            float(values[5]),
            float(values[6]),
            float(values[7]),
        )
        if values[0] == "wiktionary_shared":
            assert (values[6], values[7]) == ("1.000000", values[5])
        assert normalized == pytest.approx(index / divisor, abs=1e-5)
        checked += 1
    assert checked > 0
    assert (out_dir / "normalize_comparisons.run.json").exists()


def test_a_comparison_without_results_stops_the_run(example_dirs):
    # The example has no sense_range: its analyses.tsv is missing, and the
    # run stops instead of leaving the comparison out.
    _, results_dir = example_dirs
    with pytest.raises(subprocess.CalledProcessError) as error:
        normalize(results_dir, ["sense_range"], cell_rules=())
    assert "analyses.tsv" in error.value.stderr


def test_cell_rules_are_read_exactly_for_the_named_comparisons(example_dirs):
    # The example has the cell rules of the main comparison only. Named,
    # they are read (8 rows of pos_only, no_cells, 3 and 5 bands beside the
    # 8 of its own analyses); not named, the run stops instead of leaving
    # them out; a named comparison without cell rules stops it too, and so
    # does a name that is not among the comparisons normalized.
    _, results_dir = example_dirs
    out_dir = normalize(results_dir, ["main_comparison"])
    assert len(read_tsv(out_dir / "normalized.tsv", NORMALIZED_HEADER)) == 16
    with pytest.raises(subprocess.CalledProcessError) as error:
        normalize(results_dir, ["main_comparison"], cell_rules=())
    assert "name it by --cell-rules" in error.value.stderr
    with pytest.raises(subprocess.CalledProcessError) as error:
        normalize(results_dir, ["wiktionary_jwn"], cell_rules=("wiktionary_jwn",))
    assert "is named by --cell-rules but has no" in error.value.stderr
    with pytest.raises(subprocess.CalledProcessError) as error:
        normalize(results_dir, ["wiktionary_shared"], cell_rules=("main_comparison",))
    assert "names comparisons not normalized" in error.value.stderr


def compare_differences(dirs, hash_seed):
    """Measure the differences of the pairs at penalty 8 with few resamples."""
    processed_dir, results_dir = dirs
    options = ["--share", "penalty_8", "--seed", "7", "--resample-count", "10"]
    options += ["--shuffle-count", str(SHUFFLE_COUNT)]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(DIFFERENCES, options, hash_seed)
    return results_dir / "comparison" / "differences" / "penalty_8"


def test_the_differences_give_the_same_bytes_and_counts_by_hand(example_dirs):
    # 4 pairs, the 8 analyses of the self comparison and source_core each:
    # 36 rows. Common source nodes of main_cells: from JWN, u, x and y have
    # a translation in both PWN and Wiktionary (v and z have none): 3; from
    # PWN, a-e in both JWN and Wiktionary, by the same headword and through
    # PWN synsets: 5; from Wiktionary, whose copy a-e takes the PWN synsets
    # of the same headwords, a-e in both PWN (each itself) and JWN (e
    # through synset 5 to w): 5. source_core keeps those in the source
    # Core: x and y of the JWN Core x, y, z (u lies in the mutual pair u,
    # v): 2; a, b and c from PWN and from its Wiktionary copy: 3.
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = compare_differences(example_dirs, hash_seed)
        files = (
            out_dir / "differences.tsv",
            out_dir / "p_values.tsv",
            out_dir / "contributions.tsv",
        )
        contents.append([path.read_bytes() for path in files])
    assert contents[0] == contents[1]
    rows = read_tsv(out_dir / "differences.tsv", DIFFERENCES_HEADER)
    assert len(rows) == 36
    counts = {}
    for values in rows:
        counts[(values[0], values[1], values[2])] = int(values[3])
    assert counts[("jwn", "main_cells", "5")] == 3
    assert counts[("pwn_same_headword", "main_cells", "5")] == 5
    assert counts[("pwn_synsets", "no_cells", "1")] == 5
    assert counts[("wkt", "main_cells", "5")] == 5
    assert counts[("jwn", "source_core", "5")] == 2
    for pair in ("pwn_same_headword", "pwn_synsets", "wkt"):
        assert counts[(pair, "source_core", "5")] == 3
    # Each pair's rows end with source_core.
    assert [values[1] for values in rows[8::9]] == ["source_core"] * 4
    assert (out_dir / "compare_differences.run.json").exists()


def test_each_comparison_gets_a_p_value_over_the_common_source_nodes(example_dirs):
    # 36 rows of differences.tsv, two directions each: 72 rows, the first
    # direction of a pair, then the second. Each direction keeps all the
    # common source nodes of its pair (the counts by hand above). A
    # p-value is (1 + k) / (n + 1) for k of the n shuffles reaching the
    # observed overlap (its definition), so (n + 1) times it is a whole
    # number from 1 to n + 1, up to the six decimals written.
    #
    # core_only keeps the source Core's nodes with a translation in the
    # target Core. From PWN (Core a, b, c), c's only JWN translation u
    # lies outside the JWN Core x, y, z, so pwn_to_jwn keeps a and b, while
    # pwn_to_wkt alone keeps all three (each node translates to itself in
    # the Wiktionary copy). From Wiktionary, the same holds for wkt_to_jwn
    # and wkt_to_pwn. So the p-values of pwn_to_wkt and wkt_to_pwn are
    # over 2 nodes, where the comparisons alone have 3.
    _, results_dir = example_dirs
    out_dir = compare_differences(example_dirs, "0")
    rows = read_tsv(out_dir / "p_values.tsv", P_VALUES_HEADER)
    assert len(rows) == 72
    counts = {}
    for values in rows:
        counts[(values[0], values[1], values[2], values[4])] = int(values[5])
    for direction in ("jwn_to_pwn", "jwn_to_wkt"):
        assert counts[("jwn", "main_cells", "5", direction)] == 3
    for direction in ("pwn_to_jwn", "pwn_to_wkt"):
        assert counts[("pwn_same_headword", "main_cells", "5", direction)] == 5
    for direction in ("wkt_to_pwn", "wkt_to_jwn"):
        assert counts[("wkt", "main_cells", "5", direction)] == 5
    for pair in ("pwn_same_headword", "pwn_synsets"):
        for direction in ("pwn_to_jwn", "pwn_to_wkt"):
            assert counts[(pair, "core_only", "5", direction)] == 2
    for direction in ("wkt_to_pwn", "wkt_to_jwn"):
        assert counts[("wkt", "core_only", "5", direction)] == 2
    alone_directions = (
        ("wiktionary_shared", "pwn_to_wkt"),
        ("wiktionary_shared_synsets", "pwn_to_wkt"),
        ("wiktionary_shared_synsets", "wkt_to_pwn"),
    )
    for comparison, direction in alone_directions:
        path = results_dir / "comparison" / comparison / "penalty_8" / "analyses.tsv"
        assert read_counts(path)[(direction, "core_only", "5")][1] == 3
    directions = [values[4] for values in rows[:2]]
    assert directions == ["jwn_to_pwn", "jwn_to_wkt"]
    for values in rows:
        scaled = float(values[6]) * (SHUFFLE_COUNT + 1)
        assert scaled == pytest.approx(round(scaled), abs=1e-4)
        assert 1 <= round(scaled) <= SHUFFLE_COUNT + 1


def test_source_core_p_values_keep_the_source_core_nodes(example_dirs):
    # source_core keeps the common source nodes of main_cells in the
    # source Core (counts by hand in the test of differences.tsv): x and y
    # from JWN, a, b and c from PWN and from Wiktionary. c stays although
    # core_only drops it from pwn_to_jwn and wkt_to_jwn (its translation u
    # lies outside the JWN Core).
    out_dir = compare_differences(example_dirs, "0")
    counts = {}
    for values in read_tsv(out_dir / "p_values.tsv", P_VALUES_HEADER):
        counts[(values[0], values[1], values[4])] = int(values[5])
    expected = {
        "jwn": (("jwn_to_pwn", "jwn_to_wkt"), 2),
        "pwn_same_headword": (("pwn_to_jwn", "pwn_to_wkt"), 3),
        "pwn_synsets": (("pwn_to_jwn", "pwn_to_wkt"), 3),
        "wkt": (("wkt_to_pwn", "wkt_to_jwn"), 3),
    }
    for pair, (directions, node_count) in expected.items():
        for direction in directions:
            assert counts[(pair, "source_core", direction)] == node_count
    assert counts[("pwn_synsets", "core_only", "pwn_to_jwn")] == 2


def test_the_contributions_hold_the_nodes_of_each_p_value(example_dirs):
    # Invariants: in every pair, analysis and direction, the group "all"
    # holds the nodes over which the p-value is taken, and the groups of
    # every grouping add up to them; the rows follow p_values.tsv. By hand:
    # the JWN pair's source_core nodes x and y both translate into the PWN
    # Core (a and b), so none lies outside it.
    out_dir = compare_differences(example_dirs, "0")
    p_value_counts = {}
    order = []
    for values in read_tsv(out_dir / "p_values.tsv", P_VALUES_HEADER):
        key = (values[0], values[1], values[2], values[4])
        p_value_counts[key] = int(values[5])
        order.append(key)
    sums = {}
    seen = []
    groups = {}
    for values in read_tsv(out_dir / "contributions.tsv", PAIR_CONTRIBUTIONS_HEADER):
        key = (values[0], values[1], values[2], values[4])
        if key not in seen:
            seen.append(key)
        grouping_key = (*key, values[5])
        sums[grouping_key] = sums.get(grouping_key, 0) + int(values[7])
        groups[(*key, values[5], values[6])] = values
    assert seen == order
    for (*key, _), node_count in sums.items():
        assert node_count == p_value_counts[tuple(key)]
    jwn_key = ("jwn", "source_core", "5", "jwn_to_pwn")
    any_there = groups[(*jwn_key, "target_core_or_outside", "any_in_target_core")]
    assert (any_there[7], any_there[14]) == ("2", "1.000000")
    assert (*jwn_key, "target_core_or_outside", "none_in_target_core") not in groups


def copy_with_jwn_self_rows(dirs, tmp_path, change_row):
    """Copy the example's inputs, with jwn/all/L1's self comparison rows changed.

    change_row takes a row of self_comparison.tsv as a list and returns it,
    changed, or None to leave it out.
    """
    processed_dir, results_dir = dirs
    copied_results = tmp_path / "results"
    # Every input, but no differences an earlier test wrote.
    shutil.copytree(
        results_dir, copied_results, ignore=shutil.ignore_patterns("differences")
    )
    self_path = copied_results / "comparison" / "self_comparison" / "jwn" / "all"
    self_path = self_path / "L1" / "penalty_8" / "self_comparison.tsv"
    rows = []
    for values in read_tsv(self_path, SELF_COMPARISON_HEADER):
        changed = change_row(values)
        if changed is not None:
            rows.append(changed)
    write_tsv(self_path, SELF_COMPARISON_HEADER, rows)
    return processed_dir, copied_results


def test_an_undefined_self_index_leaves_the_normalized_values_undefined(
    example_dirs, tmp_path
):
    # jwn/all/L1's self index of main_cells 5 is written "undefined": the
    # two PWN pairs, whose first target is JWN, get no normalized index,
    # difference or interval for main_cells 5, while the index before
    # division and its difference stay defined; the JWN pair, whose
    # targets are PWN and Wiktionary, keeps its normalized values; the
    # Wiktionary pair loses its second, whose target is JWN, but keeps its
    # first, whose target is PWN.
    def make_undefined(values):
        if values[:3] == ["synset", "main_cells", "5"]:
            values[8] = "undefined"
        return values

    dirs = copy_with_jwn_self_rows(example_dirs, tmp_path, make_undefined)
    out_dir = compare_differences(dirs, "0")
    rows = {}
    for values in read_tsv(out_dir / "differences.tsv", DIFFERENCES_HEADER):
        rows[(values[0], values[1], values[2])] = dict(
            zip(DIFFERENCES_HEADER, values, strict=True)
        )
    for pair in ("pwn_same_headword", "pwn_synsets"):
        row = rows[(pair, "main_cells", "5")]
        assert row["first_self_preservation_index"] == "undefined"
        assert row["normalized_difference"] == "undefined"
        assert row["normalized_difference_low"] == "undefined"
        assert row["first_preservation_index"] != "undefined"
        assert row["difference"] != "undefined"
    assert rows[("jwn", "main_cells", "5")]["first_self_preservation_index"] != (
        "undefined"
    )
    wiktionary_row = rows[("wkt", "main_cells", "5")]
    assert wiktionary_row["second_self_preservation_index"] == "undefined"
    assert wiktionary_row["normalized_difference"] == "undefined"
    assert wiktionary_row["first_normalized_preservation_index"] != "undefined"


def test_a_self_comparison_without_an_analysis_stops_the_run(example_dirs, tmp_path):
    # The row of degrees_held 5 is left out of jwn/all/L1's self
    # comparison: an analysis the pairs need has no divisor, so the run
    # stops, naming it, and writes no differences.tsv.
    def drop_degrees(values):
        if values[:3] == ["synset", "degrees_held", "5"]:
            return None
        return values

    dirs = copy_with_jwn_self_rows(example_dirs, tmp_path, drop_degrees)
    with pytest.raises(subprocess.CalledProcessError) as error:
        compare_differences(dirs, "0")
    assert "has no ('synset', 'degrees_held', 5)" in error.value.stderr
    assert not (dirs[1] / "comparison" / "differences").exists()
