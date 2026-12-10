"""Tests for 01_compare_languages.py on the example of comparison_example.py.

The grounding shares of both graphs are estimated first with
scripts/grounding/01_estimate_grounding_shares.py, with short settings. Node counts are
worked out by hand from the example; the rest is an invariant: two
processes with different hash seeds write the same bytes.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from comparison_example import (
    make_source,
    make_target,
    make_wiktionary_source,
    write_example_graph,
)
from defgraph.common.file_io import read_tsv
from defgraph.comparison.comparison_io import ANALYSES_HEADER

REPOSITORY = Path(__file__).resolve().parent.parent
ESTIMATE = REPOSITORY / "scripts" / "grounding" / "01_estimate_grounding_shares.py"
COMPARE = REPOSITORY / "scripts" / "comparison" / "01_compare_languages.py"
SHORT_CHAINS = [
    "--size-penalty",
    "8",
    "--seed",
    "5",
    "--burn-in-sweeps",
    "1",
    "--sweeps-between-snapshots",
    "1",
    "--snapshots-per-chain",
    "40",
    "--workers",
    "1",
    "--no-repeat",
]


def run(script, options, hash_seed="0"):
    """Run a script in its own process and return what it logged."""
    environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
    result = subprocess.run(
        [sys.executable, str(script), *options],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    return result.stdout


@pytest.fixture(name="example_dirs")
def fixture_example_dirs(tmp_path):
    """Write both example graphs and estimate their grounding shares at penalty 8."""
    return write_example_dirs(tmp_path)


def write_example_dirs(tmp_path):
    """Write both example graphs and estimate their grounding shares at penalty 8."""
    processed_dir = tmp_path / "processed"
    results_dir = tmp_path / "results"
    for graph, senses in (make_source(), make_target()):
        write_example_graph(processed_dir, graph, senses)
    for graph_path in ("pwn/shared/L1", "jwn/all/L1"):
        options = ["--graph", graph_path, *SHORT_CHAINS]
        options += ["--processed-dir", str(processed_dir)]
        options += ["--results-dir", str(results_dir)]
        run(ESTIMATE, options)
    return processed_dir, results_dir


def compare(processed_dir, results_dir, hash_seed):
    """Run the main comparison at penalty 8 with few shuffles and resamples."""
    options = ["--comparison", "main_comparison", "--share", "penalty_8"]
    options += ["--seed", "7", "--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    return run(COMPARE, options, hash_seed)


def test_the_comparison_gives_the_same_bytes_whatever_the_hash_seed(example_dirs):
    processed_dir, results_dir = example_dirs
    out_dir = results_dir / "comparison" / "main_comparison" / "penalty_8"
    contents = []
    for hash_seed in ["0", "12345"]:
        compare(processed_dir, results_dir, hash_seed)
        contents.append((out_dir / "analyses.tsv").read_bytes())
    assert contents[0] == contents[1]
    assert (out_dir / "compare_languages.run.json").exists()


def test_node_counts_by_hand(example_dirs):
    # pwn_to_jwn: cycle nodes a-e all have a translation (5 of 5); Core only:
    # a, b, c, of which a and b have one in the target Core (2 of 3).
    # jwn_to_pwn: cycle nodes u, v, x, y, z; v and z have no translation,
    # so 3 of 5; Core only: x -> a and y -> b are in the source Core, z has
    # none (2 of 3).
    processed_dir, results_dir = example_dirs
    logged = compare(processed_dir, results_dir, "0")
    assert "attempt_used\tpwn/shared/L1\t1" in logged
    assert "flagged_check_count\tjwn/all/L1\t" in logged
    out_dir = results_dir / "comparison" / "main_comparison" / "penalty_8"
    counts = {}
    for values in read_tsv(out_dir / "analyses.tsv", ANALYSES_HEADER):
        counts[(values[0], values[1], values[2])] = (int(values[3]), int(values[4]))
    assert len(counts) == 8
    assert counts[("pwn_to_jwn", "main_cells", "5")] == (5, 5)
    assert counts[("pwn_to_jwn", "core_only", "5")] == (3, 2)
    assert counts[("jwn_to_pwn", "main_cells", "10")] == (5, 3)
    assert counts[("jwn_to_pwn", "core_only", "5")] == (3, 2)


def test_wiktionary_and_jwn_pair_the_main_comparisons_nodes(example_dirs):
    # The Wiktionary copy of the source has the source's nodes and edges,
    # and its nodes take the synsets of the same pwn/shared/L1 headword, so
    # every node count is the main comparison's (an invariant), worked out
    # by hand in test_node_counts_by_hand.
    processed_dir, results_dir = example_dirs
    graph, senses = make_wiktionary_source()
    write_example_graph(processed_dir, graph, senses)
    options = ["--graph", "wkt/pwn_shared/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    options = ["--comparison", "wiktionary_jwn", "--share", "penalty_8"]
    options += ["--seed", "7", "--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(COMPARE, options)
    out_dir = results_dir / "comparison" / "wiktionary_jwn" / "penalty_8"
    counts = {}
    for values in read_tsv(out_dir / "analyses.tsv", ANALYSES_HEADER):
        counts[(values[0], values[1], values[2])] = (int(values[3]), int(values[4]))
    assert len(counts) == 8
    assert counts[("wkt_to_jwn", "main_cells", "5")] == (5, 5)
    assert counts[("wkt_to_jwn", "core_only", "5")] == (3, 2)
    assert counts[("jwn_to_wkt", "main_cells", "10")] == (5, 3)
    assert counts[("jwn_to_wkt", "core_only", "5")] == (3, 2)
    # The run record lists the files of pwn/shared/L1, read for its senses.
    record = (out_dir / "compare_languages.run.json").read_text(encoding="utf-8")
    assert '"pwn/shared/L1/senses.tsv"' in record


def test_too_few_resamples_are_refused_before_any_work(tmp_path):
    options = ["--comparison", "main_comparison", "--share", "penalty_8"]
    options += ["--seed", "7", "--resample-count", "1"]
    options += ["--processed-dir", str(tmp_path), "--results-dir", str(tmp_path)]
    with pytest.raises(subprocess.CalledProcessError) as error:
        run(COMPARE, options)
    assert "--resample-count must be at least 2" in error.value.stderr


def write_wiktionary_dirs(tmp_path):
    """Write the example graphs and the Wiktionary copy, with their shares."""
    processed_dir, results_dir = write_example_dirs(tmp_path)
    graph, senses = make_wiktionary_source()
    write_example_graph(processed_dir, graph, senses)
    options = ["--graph", "wkt/pwn_shared/L1", *SHORT_CHAINS]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(ESTIMATE, options)
    return processed_dir, results_dir


def read_counts(analyses_path):
    """Return (cycle nodes, source nodes) by direction, analysis and bands."""
    counts = {}
    for values in read_tsv(analyses_path, ANALYSES_HEADER):
        counts[(values[0], values[1], values[2])] = (int(values[3]), int(values[4]))
    return counts


def test_pwn_and_wiktionary_compared_through_pwn_synsets(tmp_path):
    # The Wiktionary copy has the source's nodes and edges, and each of its
    # nodes takes the synsets of the same pwn/shared/L1 headword, so every
    # node translates to itself: pwn_to_wkt keeps the 5 cycle nodes a-e,
    # and core_only the 3 of the Core a, b, c, all in the target Core; the
    # way back is the same.
    processed_dir, results_dir = write_wiktionary_dirs(tmp_path)
    options = ["--comparison", "wiktionary_shared_synsets", "--share", "penalty_8"]
    options += ["--seed", "7", "--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(COMPARE, options)
    out_dir = results_dir / "comparison" / "wiktionary_shared_synsets" / "penalty_8"
    counts = read_counts(out_dir / "analyses.tsv")
    assert len(counts) == 8
    assert counts[("pwn_to_wkt", "main_cells", "5")] == (5, 5)
    assert counts[("pwn_to_wkt", "core_only", "5")] == (3, 3)
    assert counts[("wkt_to_pwn", "main_cells", "10")] == (5, 5)
    assert counts[("wkt_to_pwn", "core_only", "5")] == (3, 3)


# The cell rules as analyses.tsv writes them (directions.CELL_RULE_ANALYSES).
CELL_RULE_ROWS = [
    ("main_cells", "3"),
    ("degrees_held", "5"),
    ("pos_only", "1"),
    ("no_cells", "1"),
]


def compare_cell_rules(processed_dir, results_dir, hash_seed):
    """Run the cell rules of the main comparison at penalty 8."""
    options = ["--comparison", "main_comparison", "--share", "penalty_8"]
    options += ["--analyses", "cell_rules"]
    options += ["--seed", "7", "--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    return run(COMPARE, options, hash_seed)


def test_the_cell_rules_go_to_their_own_folder_with_the_same_bytes(example_dirs):
    # The four cell rules in both directions: 8 rows. Their nodes are those
    # of main_cells (test_node_counts_by_hand): pwn_to_jwn keeps 5 of 5,
    # jwn_to_pwn 3 of 5. The comparison's own analyses.tsv is not written.
    processed_dir, results_dir = example_dirs
    share_dir = results_dir / "comparison" / "main_comparison" / "penalty_8"
    out_dir = share_dir / "cell_rules"
    contents = []
    for hash_seed in ["0", "12345"]:
        compare_cell_rules(processed_dir, results_dir, hash_seed)
        contents.append((out_dir / "analyses.tsv").read_bytes())
    assert contents[0] == contents[1]
    assert not (share_dir / "analyses.tsv").exists()
    counts = read_counts(out_dir / "analyses.tsv")
    expected_rows = []
    for direction in ("pwn_to_jwn", "jwn_to_pwn"):
        for analysis, bands in CELL_RULE_ROWS:
            expected_rows.append((direction, analysis, bands))
    assert sorted(counts) == sorted(expected_rows)
    assert counts[("pwn_to_jwn", "no_cells", "1")] == (5, 5)
    assert counts[("jwn_to_pwn", "pos_only", "1")] == (5, 3)
    assert (out_dir / "compare_languages.run.json").exists()
