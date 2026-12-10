"""Tests for 02_compare_with_itself.py on the example of comparison_example.py.

The grounding shares are estimated first with
scripts/grounding/01_estimate_grounding_shares.py, with short settings. Row and node
counts are worked out by hand from the example; the index by the same
headword is 1 (an invariant); the rest is an invariant too: two processes
with different hash seeds write the same bytes.
"""

import pytest

from defgraph.common.file_io import read_tsv
from defgraph.comparison.self_comparison_io import (
    SELF_COMPARISON_HEADER,
    SPLIT_HALVES_HEADER,
)
from test_compare_languages import (
    REPOSITORY,
    run,
    write_example_dirs,
    write_wiktionary_dirs,
)

COMPARE_WITH_ITSELF = (
    REPOSITORY / "scripts" / "comparison" / "02_compare_with_itself.py"
)
SELF_DIR = ("comparison", "self_comparison")


def compare_with_itself(dirs, graph_path, hash_seed="0"):
    """Compare one example graph with itself at penalty 8, with few resamples."""
    processed_dir, results_dir = dirs
    options = ["--graph", graph_path, "--share", "penalty_8"]
    options += ["--seed", "7", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(COMPARE_WITH_ITSELF, options, hash_seed)
    return results_dir.joinpath(*SELF_DIR, *graph_path.split("/"), "penalty_8")


@pytest.fixture(name="example_dirs")
def fixture_example_dirs(tmp_path):
    """Write both example graphs and estimate their grounding shares at penalty 8."""
    return write_example_dirs(tmp_path)


def test_the_self_comparison_gives_the_same_bytes_whatever_the_hash_seed(
    example_dirs,
):
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = compare_with_itself(example_dirs, "pwn/shared/L1", hash_seed)
        contents.append(
            (
                (out_dir / "self_comparison.tsv").read_bytes(),
                (out_dir / "split_halves.tsv").read_bytes(),
            )
        )
    assert contents[0] == contents[1]
    assert (out_dir / "compare_with_itself.run.json").exists()


def test_rows_and_node_counts_by_hand(example_dirs):
    # pwn/shared/L1 by synsets and by the same headword, 8 analyses each:
    # 16 rows. Every node of the example has a synset of its own, so each
    # translates to itself: the 5 cycle nodes a-e are kept, and the 3 of
    # the Core for core_only. By the same headword the index is 1.
    out_dir = compare_with_itself(example_dirs, "pwn/shared/L1")
    rows = read_tsv(out_dir / "self_comparison.tsv", SELF_COMPARISON_HEADER)
    assert len(rows) == 16
    counts = {}
    indexes = {}
    for values in rows:
        counts[(values[0], values[1], values[2])] = int(values[3])
        indexes[(values[0], values[1], values[2])] = values[8]
    assert counts[("synset", "main_cells", "5")] == 5
    assert counts[("synset", "core_only", "5")] == 3
    assert counts[("same_headword", "no_cells", "1")] == 5
    assert indexes[("same_headword", "main_cells", "5")] == "1.000000"
    split_rows = read_tsv(out_dir / "split_halves.tsv", SPLIT_HALVES_HEADER)
    assert len(split_rows) == 16
    # jwn/all/L1 has only the rule by synsets: 8 rows.
    jwn_dir = compare_with_itself(example_dirs, "jwn/all/L1")
    assert len(read_tsv(jwn_dir / "self_comparison.tsv", SELF_COMPARISON_HEADER)) == 8


def test_a_wiktionary_graph_takes_the_senses_of_pwn_shared(tmp_path):
    # The Wiktionary copy: through PWN headwords and by the same headword,
    # 16 rows; the run record lists the files of pwn/shared/L1, read for
    # its senses. Each node takes the one synset of the same PWN headword,
    # so the 5 cycle nodes are kept.
    out_dir = compare_with_itself(write_wiktionary_dirs(tmp_path), "wkt/pwn_shared/L1")
    rows = read_tsv(out_dir / "self_comparison.tsv", SELF_COMPARISON_HEADER)
    assert len(rows) == 16
    assert rows[0][:4] == ["pwn_headword", "main_cells", "5", "5"]
    record = (out_dir / "compare_with_itself.run.json").read_text(encoding="utf-8")
    assert '"pwn/shared/L1/senses.tsv"' in record
