"""Tests for english_nodes.py and scripts/comparison/06_check_english_nodes.py.

The example of comparison_example.py, with a Wiktionary graph written here
that lacks the PWN nodes c and f: its nodes a, b, d and e, with the cycle
a -> b -> d -> a and e defining a, each with a synset of its own. Counts
and the self index are worked out by hand in the comments; the rest are
invariants: the divisors are the self comparisons the files hold, and two
processes with different hash seeds write the same bytes.
"""

from dataclasses import replace

import pytest

from comparison_example import (
    WIKTIONARY_ID,
    make_example_languages,
    make_graph,
    make_senses,
    write_example_graph,
)
from defgraph.common.file_io import read_tsv
from defgraph.comparison.english_nodes import (
    find_english_nodes,
    keep_english_senses,
)
from defgraph.comparison.normalization_io import DIFFERENCES_HEADER, P_VALUES_HEADER
from defgraph.comparison.self_comparison_io import read_self_indexes
from defgraph.graph.types import DefinitionGraph, Edge, GraphId, Node
from test_compare_languages import (
    ESTIMATE,
    REPOSITORY,
    SHORT_CHAINS,
    run,
    write_example_dirs,
)
from test_compare_with_itself import compare_with_itself

CHECK = REPOSITORY / "scripts" / "comparison" / "06_check_english_nodes.py"
WIKTIONARY_EDGES = [("a", "b"), ("b", "d"), ("d", "a"), ("e", "a")]
WIKTIONARY_SYNSETS = {"a": [101], "b": [102], "d": [104], "e": [105]}


def nodes(*lemmas):
    """Return the nouns with the given lemmas."""
    return frozenset(Node(lemma, "n") for lemma in lemmas)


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
    for graph_path in ("jwn/all/L1", "wkt/pwn_shared/L1"):
        compare_with_itself(dirs, graph_path)
    return dirs


def check(dirs, hash_seed="0"):
    """Run the check at penalty 8 with few shuffles and resamples."""
    processed_dir, results_dir = dirs
    options = ["--share", "penalty_8", "--seed", "7"]
    options += ["--shuffle-count", "20", "--resample-count", "5"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run(CHECK, options, hash_seed)
    return results_dir / "comparison" / "english_nodes_check" / "penalty_8"


def test_pwn_keeps_only_the_senses_of_its_english_nodes():
    # The PWN example has a-f, one sense each; with English nodes a, b, d
    # and e, c and f lose their senses (synsets 3 and 6), the rest keep
    # theirs, and the graph stays.
    pwn, _ = make_example_languages()
    kept = keep_english_senses(pwn, nodes("a", "b", "d", "e"))
    kept_nodes = {sense.node for sense in kept.senses}
    assert kept_nodes == nodes("a", "b", "d", "e")
    assert len(kept.senses) == 4
    assert kept.graph == pwn.graph


def test_every_english_node_must_be_a_pwn_node():
    pwn, _ = make_example_languages()
    a, b, q = Node("a", "n"), Node("b", "n"), Node("q", "n")
    graph = DefinitionGraph(WIKTIONARY_ID, (a, b), (Edge(a, b),))
    wiktionary = replace(pwn, graph=graph)
    assert find_english_nodes(wiktionary, pwn) == nodes("a", "b")
    graph = DefinitionGraph(WIKTIONARY_ID, (a, q), (Edge(a, q),))
    with pytest.raises(ValueError, match="1 Wiktionary nodes are not PWN nodes"):
        find_english_nodes(replace(pwn, graph=graph), pwn)


def test_the_check_gives_the_same_bytes_whatever_the_hash_seed(example_dirs):
    contents = []
    for hash_seed in ["0", "12345"]:
        out_dir = check(example_dirs, hash_seed)
        files = (out_dir / "differences.tsv", out_dir / "p_values.tsv")
        contents.append([path.read_bytes() for path in files])
    assert contents[0] == contents[1]
    assert (out_dir / "check_english_nodes.run.json").exists()


def test_the_check_by_hand(example_dirs):
    # From JWN: x (synset 1) -> a and y (2, 4) -> b, d in both PWN and
    # Wiktionary; u's only translation c (3) is no English node, so u is
    # dropped: 2 common source nodes, where the main comparison keeps 3.
    # From PWN: a, b, d, e have translations in JWN and are English nodes;
    # c has no sense left: 4, where the main comparison keeps 5. The self
    # comparison of PWN with English nodes only: a, b, d, e each translate
    # to themselves alone, in one cell, so the grounding and translation
    # shares are equal and the index is 1.
    _, results_dir = example_dirs
    out_dir = check(example_dirs)
    rows = {}
    for values in read_tsv(out_dir / "differences.tsv", DIFFERENCES_HEADER):
        rows[(values[0], values[1], values[2])] = dict(
            zip(DIFFERENCES_HEADER, values, strict=True)
        )
    assert len(rows) == 16
    jwn_row = rows[("jwn", "main_cells", "5")]
    assert jwn_row["common_source_node_count"] == "2"
    assert jwn_row["first_comparison"] == "english_nodes"
    assert jwn_row["second_comparison"] == "wiktionary_jwn"
    assert jwn_row["first_self_preservation_index"] == "1.000000"
    pwn_row = rows[("pwn", "main_cells", "5")]
    assert pwn_row["common_source_node_count"] == "4"
    # Invariant: from PWN the divisors are the self comparisons of JWN and
    # of Wiktionary as their files hold them.
    jwn_self = read_self_indexes(results_dir, GraphId("jwn", "all", "L1"), "penalty_8")
    wkt_self = read_self_indexes(results_dir, WIKTIONARY_ID, "penalty_8")
    assert float(pwn_row["first_self_preservation_index"]) == pytest.approx(
        jwn_self[("synset", "main_cells", 5)], abs=1e-6
    )
    assert float(pwn_row["second_self_preservation_index"]) == pytest.approx(
        wkt_self[("pwn_headword", "main_cells", 5)], abs=1e-6
    )
    p_rows = read_tsv(out_dir / "p_values.tsv", P_VALUES_HEADER)
    assert len(p_rows) == 32
    counts = {}
    for values in p_rows:
        counts[(values[0], values[1], values[2], values[4])] = values[5]
    assert counts[("jwn", "main_cells", "5", "jwn_to_pwn")] == "2"
    assert counts[("jwn", "main_cells", "5", "jwn_to_wkt")] == "2"
    assert counts[("pwn", "main_cells", "5", "pwn_to_jwn")] == "4"
    assert counts[("pwn", "main_cells", "5", "pwn_to_wkt")] == "4"
