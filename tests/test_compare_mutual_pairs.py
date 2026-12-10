"""Tests for 09_compare_mutual_pairs.py on the graphs of mutual_pair_example.py.

The row is worked out by hand from the example (see test_kept_row_by_hand
in test_mutual_pairs.py for the reasoning); the rest is an invariant: two
processes with different hash seeds write the same bytes.
"""

import pytest

from defgraph.common.file_io import read_tsv
from defgraph.mutual_pairs.mutual_pairs_io import JWN_PAIRS_KEPT_HEADER
from mutual_pair_example import write_example
from test_compare_languages import REPOSITORY, run

COMPARE_MUTUAL_PAIRS = (
    REPOSITORY / "scripts" / "comparison" / "09_compare_mutual_pairs.py"
)


@pytest.fixture(name="example_dirs")
def fixture_example_dirs(tmp_path):
    """Write the three example graphs."""
    processed_dir = tmp_path / "processed"
    results_dir = tmp_path / "results"
    write_example(processed_dir)
    return processed_dir, results_dir


def compare_mutual_pairs(dirs, hash_seed="0"):
    """Run the script on the example and return its output folder."""
    processed_dir, results_dir = dirs
    options = ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(COMPARE_MUTUAL_PAIRS, options, hash_seed)
    return results_dir / "mutual_pairs"


def test_the_script_gives_the_same_bytes_whatever_the_hash_seed(example_dirs):
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = compare_mutual_pairs(example_dirs, hash_seed)
        contents.append((out_dir / "jwn_pairs_kept.tsv").read_bytes())
    assert contents[0] == contents[1]
    assert (out_dir / "compare_mutual_pairs.run.json").exists()


def test_the_rows_by_hand(example_dirs):
    # All 3 JWN mutual pairs, 2 with a candidate pair; PWN keeps (jc, jd),
    # Wiktionary (ja, jb): shares 0.5 and 0.5, difference 0 -/+ 1.385929.
    # Every pair is a component of two nodes, so that row is the same; the
    # Core jg, jh, ji and the other components hold no pair.
    out_dir = compare_mutual_pairs(example_dirs)
    rows = read_tsv(out_dir / "jwn_pairs_kept.tsv", JWN_PAIRS_KEPT_HEADER)
    no_pair = ["0", "0", "0", "undefined", "0", "undefined", "0", "undefined"]
    no_pair += ["0", "0", "0", "undefined", "undefined", "undefined"]
    assert rows[1:] == [
        ["two_node_component", *rows[0][1:]],
        ["Core", *no_pair],
        ["other_component", *no_pair],
    ]
    assert rows[:1] == [
        [
            "all",
            "3",
            "2",
            "2",
            "1.000000",
            "1",
            "0.500000",
            "1",
            "0.500000",
            "0",
            "1",
            "1",
            "0.000000",
            "-1.385929",
            "1.385929",
        ]
    ]
