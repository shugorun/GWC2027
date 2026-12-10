"""Tests for grounding/summary.py, summary_io.py and 02_summarize_grounding_run.py.

A run is written here by hand: two attempts, of which only the second
counts, with three snapshots of two chains, three Core nodes and two
nodes of another component. The expected values are worked out in the
comments; two processes with different hash seeds must write the same
bytes.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.grounding.grounding_io import (
    CHECKS_HEADER,
    SHARES_HEADER,
    SIZES_HEADER,
)
from defgraph.grounding.summary_io import (
    SUMMARY_HEADER,
    read_checks,
    read_share_rows,
    read_sizes,
)

REPOSITORY = Path(__file__).resolve().parent.parent
SCRIPT = REPOSITORY / "scripts" / "grounding" / "02_summarize_grounding_run.py"
# Attempt 1 was flagged and repeated: its sets of 100 nodes must not count.
# Attempt 2: chain 0 has sets of 10 and 12 nodes, chain 1 one of 11.
SIZE_ROWS = [
    ["1", "0", "0", "200", "100"],
    ["2", "0", "0", "20", "10"],
    ["2", "0", "1", "21", "12"],
    ["2", "1", "0", "22", "11"],
]
# Attempt 1's drift of 9 was flagged; attempt 2's checks all pass.
CHECK_ROWS = [
    ["1", "drift_after_pruning", "0", "9.000000", "4.000000", "yes"],
    ["2", "drift_before_pruning", "0", "-1.500000", "4.000000", "no"],
    ["2", "drift_before_pruning", "1", "0.700000", "4.000000", "no"],
    ["2", "drift_after_pruning", "all", "0.900000", "4.000000", "no"],
    ["2", "between_start_ratio", "all", "0.990000", "1.100000", "no"],
    ["2", "far_chain_ratio", "0", "1.020000", "1.500000", "no"],
    ["2", "far_chain_ratio", "1", "1.070000", "1.500000", "no"],
]
# The Core (component 0) a, b, c; the mutual pair d, e (component 1).
SHARE_ROWS = [
    ["0", "a", "n", "0.500000", "0.001000"],
    ["0", "b", "n", "0.300000", "0.006000"],
    ["0", "c", "n", "0.200000", "0.002000"],
    ["1", "d", "n", "0.500000", "0.000000"],
    ["1", "e", "n", "0.500000", "0.000000"],
]


def write_run(results_dir, checks=CHECK_ROWS):
    """Write the run of the example as pwn/shared/L1 at penalty 8."""
    run_dir = results_dir / "grounding" / "pwn" / "shared" / "L1" / "penalty_8"
    run_dir.mkdir(parents=True)
    write_tsv(run_dir / "sizes.tsv", SIZES_HEADER, SIZE_ROWS)
    write_tsv(run_dir / "checks.tsv", CHECKS_HEADER, checks)
    write_tsv(run_dir / "shares.tsv", SHARES_HEADER, SHARE_ROWS)
    return run_dir


def summarize(results_dir, hash_seed="0"):
    """Run the script on the example and return the rows of summary.tsv."""
    environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
    options = ["--graph", "pwn/shared/L1", "--share", "penalty_8"]
    options += ["--results-dir", str(results_dir)]
    subprocess.run(
        [sys.executable, str(SCRIPT), *options],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    out_dir = results_dir / "grounding_summary" / "pwn" / "shared" / "L1"
    return out_dir / "penalty_8"


def test_the_summary_by_hand(tmp_path):
    # Attempt 2 only: 2 chains, 3 sets, mean size (10 + 12 + 11) / 3 = 11.
    # Outside the Core d and e add 0.5 + 0.5 = 1, so the whole graph's mean
    # set size is 12, of which 1 / 12 = 8.333333% outside the Core. Core
    # errors 0.001, 0.006, 0.002: median 0.002 (their mean is 0.003),
    # largest 0.006. Drifts
    # |-1.5|, 0.7, 0.9: largest 1.5 (attempt 1's 9 does not count); far
    # chain ratios 1.02 and 1.07: largest 1.07; no check of attempt 2 is
    # flagged.
    write_run(tmp_path)
    out_dir = summarize(tmp_path)
    assert read_tsv(out_dir / "summary.tsv", SUMMARY_HEADER) == [
        ["attempt", "2"],
        ["chain_count", "2"],
        ["set_count", "3"],
        ["core_mean_set_size", "11.000000"],
        ["other_component_set_size", "1.000000"],
        ["whole_graph_mean_set_size", "12.000000"],
        ["other_component_percent", "8.333333"],
        ["core_node_count", "3"],
        ["median_monte_carlo_error", "0.002000"],
        ["largest_monte_carlo_error", "0.006000"],
        ["largest_drift", "1.500000"],
        ["between_start_ratio", "0.990000"],
        ["largest_far_chain_ratio", "1.070000"],
        ["flagged_check_count", "0"],
    ]
    assert (out_dir / "summarize_grounding_run.run.json").exists()


def test_a_run_without_checks_has_undefined_check_values(tmp_path):
    # A random-order run writes no check: its check values are undefined,
    # and none is flagged.
    write_run(tmp_path, checks=[])
    rows = dict(read_tsv(summarize(tmp_path) / "summary.tsv", SUMMARY_HEADER))
    assert rows["largest_drift"] == "undefined"
    assert rows["between_start_ratio"] == "undefined"
    assert rows["largest_far_chain_ratio"] == "undefined"
    assert rows["flagged_check_count"] == "0"


def test_the_summary_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    contents = []
    for hash_seed in ["0", "12345"]:
        results_dir = tmp_path / hash_seed
        write_run(results_dir)
        contents.append(
            (summarize(results_dir, hash_seed) / "summary.tsv").read_bytes()
        )
    assert contents[0] == contents[1]


def test_the_run_files_are_read_as_written(tmp_path):
    run_dir = write_run(tmp_path)
    sizes = read_sizes(run_dir)
    assert (sizes[1].attempt, sizes[1].chain, sizes[1].size_after_pruning) == (2, 0, 10)
    checks = read_checks(run_dir)
    assert checks[0].is_flagged
    assert not checks[1].is_flagged
    assert checks[4].chain == "all"
    shares = read_share_rows(run_dir)
    assert (shares[3].component, shares[3].node.lemma, shares[3].share) == (1, "d", 0.5)


def test_a_flag_other_than_yes_or_no_is_refused(tmp_path):
    bad_checks = [["2", "far_chain_ratio", "0", "1.020000", "1.500000", "maybe"]]
    run_dir = write_run(tmp_path, checks=bad_checks)
    with pytest.raises(ValueError, match="not yes or no"):
        read_checks(run_dir)


def test_a_run_without_a_core_node_is_refused(tmp_path):
    run_dir = write_run(tmp_path)
    write_tsv(run_dir / "shares.tsv", SHARES_HEADER, SHARE_ROWS[3:])
    with pytest.raises(subprocess.CalledProcessError) as error:
        summarize(tmp_path)
    assert "no Core node" in error.value.stderr


def test_a_flag_of_the_last_attempt_is_counted(tmp_path):
    # Attempt 1's flag does not count (the test above gives 0); a flag of
    # attempt 2 does: 1.
    flagged = [
        *CHECK_ROWS[:-1],
        ["2", "far_chain_ratio", "1", "1.700000", "1.500000", "yes"],
    ]
    write_run(tmp_path, checks=flagged)
    rows = dict(read_tsv(summarize(tmp_path) / "summary.tsv", SUMMARY_HEADER))
    assert rows["flagged_check_count"] == "1"
    assert rows["largest_far_chain_ratio"] == "1.700000"


def test_a_last_attempt_without_every_check_is_refused(tmp_path):
    # checks.tsv holds checks, but attempt 2, the last, has no
    # between_start_ratio: the file is cut, so the run stops. With only
    # attempt 1's checks, attempt 2 has none of them.
    without_ratio = [row for row in CHECK_ROWS if row[1] != "between_start_ratio"]
    write_run(tmp_path / "cut", checks=without_ratio)
    with pytest.raises(subprocess.CalledProcessError) as error:
        summarize(tmp_path / "cut")
    assert "attempt 2 has no between_start_ratio" in error.value.stderr
    write_run(tmp_path / "earlier", checks=CHECK_ROWS[:1])
    with pytest.raises(subprocess.CalledProcessError) as error:
        summarize(tmp_path / "earlier")
    assert "attempt 2 has no drift_before_pruning" in error.value.stderr
