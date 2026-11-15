"""Tests for comparison_io.py and consistency.py.

Expected values come from invariants (a file read back equals what was
written) and from the example of comparison_example.py, worked out by hand.
"""

import numpy as np
import pytest

from comparison_example import SOURCE_ID, make_example_languages
from defgraph.common.file_io import read_tsv, write_tsv
from defgraph.comparison.analysis import MonteCarloErrors, OverlapMeasures
from defgraph.comparison.comparison_io import (
    ANALYSES_FILE,
    ANALYSES_HEADER,
    find_last_attempt,
    format_value,
    get_grounding_dir,
    list_grounding_sha256,
    list_snapshot_paths,
    read_core_nodes,
    read_last_attempt_flags,
    read_shares,
    read_snapshots,
    write_analyses,
)
from defgraph.comparison.consistency import (
    check_checked_attempt,
    check_core_nodes,
    check_shares_file,
)
from defgraph.comparison.directions import AnalysisRow
from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, Edge, Node
from defgraph.grounding.grounding_io import (
    CHECKS_FILE,
    CHECKS_HEADER,
    CORE_NODES_FILE,
    CORE_NODES_HEADER,
    write_core_nodes,
    write_shares,
    write_snapshots,
)


def write_chain_files(folder, attempt, chain_count):
    """Write snapshot files of chains 0 to chain_count - 1 of one attempt."""
    snapshots = np.packbits(np.array([[1, 0, 1]], dtype=np.uint8), axis=1)
    for chain in range(chain_count):
        write_snapshots(folder, attempt, chain, snapshots)


def test_the_last_attempt_is_found_and_must_be_whole(tmp_path):
    with pytest.raises(ValueError, match="no snapshot"):
        find_last_attempt(tmp_path)
    write_chain_files(tmp_path, 1, 8)
    assert find_last_attempt(tmp_path) == 1
    write_chain_files(tmp_path, 2, 7)
    with pytest.raises(ValueError, match="lacks a chain"):
        find_last_attempt(tmp_path)
    write_chain_files(tmp_path, 2, 8)
    assert find_last_attempt(tmp_path) == 2
    paths = list_snapshot_paths(tmp_path, 2)
    assert [path.name for path in paths[:2]] == [
        "core_snapshots_attempt2_chain0.npy",
        "core_snapshots_attempt2_chain1.npy",
    ]
    assert read_snapshots(paths[:1])[0].tolist() == [[160]]


def test_snapshots_of_another_kind_are_refused(tmp_path):
    path = tmp_path / "core_snapshots_attempt1_chain0.npy"
    np.save(path, np.zeros(3, dtype=np.uint8), allow_pickle=False)
    with pytest.raises(ValueError, match="packed bits"):
        read_snapshots([path])


def test_core_nodes_and_shares_are_read_back(tmp_path):
    nodes = (Node("a", "n"), Node("b", "n"))
    core = index_graph(
        DefinitionGraph(
            SOURCE_ID, nodes, (Edge(nodes[0], nodes[1]), Edge(nodes[1], nodes[0]))
        )
    )
    write_core_nodes(tmp_path, core)
    assert read_core_nodes(tmp_path) == nodes
    write_shares(tmp_path, [(0, nodes[0], 0.25, 0.01), (0, nodes[1], 0.75, 0.01)])
    assert read_shares(tmp_path) == {nodes[0]: 0.25, nodes[1]: 0.75}
    write_tsv(tmp_path / CORE_NODES_FILE, CORE_NODES_HEADER, [["1", "a", "n"]])
    with pytest.raises(ValueError, match="out of order"):
        read_core_nodes(tmp_path)


def test_the_flags_of_the_last_attempt_are_counted(tmp_path):
    rows = [
        ["1", "drift_after_pruning", "all", "5.000000", "4.000000", "yes"],
        ["1", "between_start_ratio", "all", "1.200000", "1.100000", "yes"],
        ["2", "drift_after_pruning", "all", "1.000000", "4.000000", "no"],
    ]
    write_tsv(tmp_path / CHECKS_FILE, CHECKS_HEADER, rows)
    assert read_last_attempt_flags(tmp_path) == (2, 0)
    write_tsv(tmp_path / CHECKS_FILE, CHECKS_HEADER, rows[:2])
    assert read_last_attempt_flags(tmp_path) == (1, 2)
    write_tsv(tmp_path / CHECKS_FILE, CHECKS_HEADER, [])
    assert read_last_attempt_flags(tmp_path) == (0, 0)


def test_input_hashes_are_listed_by_path_under_the_results(tmp_path):
    grounding_dir = get_grounding_dir(tmp_path, SOURCE_ID, "penalty_8")
    assert (
        grounding_dir == tmp_path / "grounding" / "pwn" / "shared" / "L1" / "penalty_8"
    )
    grounding_dir.mkdir(parents=True)
    write_chain_files(grounding_dir, 1, 8)
    for name in ["core_nodes.tsv", "shares.tsv", "checks.tsv"]:
        (grounding_dir / name).write_bytes(b"x")
    hashes = list_grounding_sha256(tmp_path, grounding_dir, 1)
    assert len(hashes) == 3 + 8
    assert "grounding/pwn/shared/L1/penalty_8/shares.tsv" in hashes


def test_rows_are_written_with_undefined_values(tmp_path):
    measures = OverlapMeasures(0.5, 0.4, 0.4, None, 1.25, 1.0, None)
    row = AnalysisRow(
        direction="pwn_to_jwn",
        analysis="main_cells",
        band_count=5,
        cycle_node_count=3,
        source_node_count=2,
        cell_count=2,
        median_cell_size=1.0,
        small_cell_node_count=2,
        coverage_share=0.75,
        measures=measures,
        errors=MonteCarloErrors(None, 0.125),
        rank_correlation_in_degree=None,
        rank_correlation_out_degree=-0.5,
    )
    path = write_analyses(tmp_path / "out", [row])
    assert path.name == ANALYSES_FILE
    (values,) = read_tsv(path, ANALYSES_HEADER)
    assert values[:5] == ["pwn_to_jwn", "main_cells", "5", "3", "2"]
    assert values[12:16] == ["undefined", "undefined", "1.000000", "undefined"]
    assert values[-2:] == ["undefined", "-0.500000"]
    assert format_value(1 / 3) == "0.333333"


def test_the_checked_attempt_must_be_the_one_used():
    # Chains: checks of attempt 2 go with snapshots of attempt 2, not 1.
    check_checked_attempt(2, 2, is_chains=True)
    with pytest.raises(ValueError, match="ends at attempt 1"):
        check_checked_attempt(1, 2, is_chains=True)
    # Random-order draws have no check (attempt 0 in checks.tsv).
    check_checked_attempt(0, 1, is_chains=False)
    with pytest.raises(ValueError, match="should have none"):
        check_checked_attempt(1, 1, is_chains=False)


def test_core_nodes_must_match_the_graph():
    source, _ = make_example_languages()
    a, b, c = Node("a", "n"), Node("b", "n"), Node("c", "n")
    check_core_nodes((a, b, c), source)
    with pytest.raises(ValueError, match="does not list the Core"):
        check_core_nodes((b, a, c), source)


def test_shares_file_must_match_the_snapshots():
    # The example's shares: a 0.5, b 0.25, c 0.25 (Core), d and e 1/2.
    source, _ = make_example_languages()
    shares = {Node("a", "n"): 0.5, Node("b", "n"): 0.25, Node("c", "n"): 0.25}
    shares[Node("d", "n")] = 0.5
    shares[Node("e", "n")] = 0.5
    check_shares_file(shares, source)
    shares[Node("b", "n")] = 0.26
    with pytest.raises(ValueError, match=r"gives 0\.26"):
        check_shares_file(shares, source)
    del shares[Node("b", "n")]
    with pytest.raises(ValueError, match="other nodes"):
        check_shares_file(shares, source)
