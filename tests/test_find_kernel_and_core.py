"""Tests for 04_find_kernel_and_core.py and src/defgraph/kernel/kernel_io.py.

The script is run on the sample graphs (tests/graph_sample). The expected
files are those of the Kernel and components worked out by hand in
test_kernel.py and test_components.py, and the expected SHA-256 values
are computed here from the sample files themselves.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from defgraph.graph.types import DefinitionGraph, Edge, Node, Sense, parse_graph_path
from defgraph.kernel.kernel_io import write_components, write_kernel_nodes
from defgraph.kernel.sizes import count_graph_sizes

REPOSITORY = Path(__file__).resolve().parent.parent
SCRIPT = REPOSITORY / "scripts" / "graphs" / "04_find_kernel_and_core.py"
SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"
GRAPH_FILE_NAMES = [
    "nodes.tsv",
    "edges.tsv",
    "senses.tsv",
    "segments.tsv",
    "mentions.tsv",
]

# The Kernel of pwn/all/L0 worked out by hand in test_kernel.py.
PWN_ALL_L0_KERNEL_NODES = (
    b"lemma\tpos\r\n"
    b"hot\ta\r\n"
    b"animal\tn\r\n"
    b"bark\tn\r\n"
    b"dog\tn\r\n"
    b"thing\tn\r\n"
    b"tree\tn\r\n"
    b"bark\tv\r\n"
    b"move\tv\r\n"
)
# The components of pwn/all/L0 worked out by hand in test_components.py.
PWN_ALL_L0_COMPONENTS = (
    b"component\tlemma\tpos\r\n"
    b"0\tanimal\tn\r\n"
    b"0\tthing\tn\r\n"
    b"0\tmove\tv\r\n"
    b"1\tbark\tn\r\n"
    b"1\ttree\tn\r\n"
    b"2\tdog\tn\r\n"
    b"2\tbark\tv\r\n"
)


def run_script(graph_path, results_dir, seed="0"):
    """Run the script on a sample graph in its own process; return what it logged."""
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(SCRIPT),
        "--graph",
        graph_path,
        "--processed-dir",
        str(SAMPLE_DIR),
        "--results-dir",
        str(results_dir),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, env=environment
    )
    return result.stdout


def test_the_script_writes_the_hand_worked_answer_of_pwn_all_l0(tmp_path):
    logged = run_script("pwn/all/L0", tmp_path)
    out_dir = tmp_path / "kernel_and_core" / "pwn" / "all" / "L0"
    assert (out_dir / "kernel_nodes.tsv").read_bytes() == PWN_ALL_L0_KERNEL_NODES
    assert (out_dir / "components.tsv").read_bytes() == PWN_ALL_L0_COMPONENTS
    names = sorted(path.name for path in out_dir.iterdir())
    assert names == [
        "components.tsv",
        "find_kernel_and_core.run.json",
        "kernel_nodes.tsv",
        "sizes.tsv",
    ]
    # From the hand calculations: 14 nodes, 22 edges and 15 senses
    # (README); 14 synsets, since dog and domestic_dog share 00000040-n;
    # 5 mutual pairs (animal-thing, animal-move, thing-move, bark/n-tree,
    # dog-bark/v); a Kernel of 8 nodes and 13 edges; 3 components of 3 + 2
    # + 2 nodes; a Core of 3 nodes and 6 edges, the largest other
    # component of 2.
    sizes = [
        ("node_count", "14"),
        ("edge_count", "22"),
        ("sense_count", "15"),
        ("definition_count", "14"),
        ("mutual_pair_count", "5"),
        ("kernel_node_count", "8"),
        ("kernel_edge_count", "13"),
        ("component_count", "3"),
        ("component_node_count", "7"),
        ("core_node_count", "3"),
        ("core_edge_count", "6"),
        ("largest_other_component_node_count", "2"),
    ]
    expected_lines = ["graph\tpwn/all/L0"]
    expected_file = b"name\tvalue\r\n"
    for name, value in sizes:
        expected_lines.append(f"{name}\t{value}")
        expected_file += f"{name}\t{value}\r\n".encode()
    assert logged.splitlines() == expected_lines
    assert (out_dir / "sizes.tsv").read_bytes() == expected_file


def test_the_run_record_holds_the_sha256_of_every_graph_file(tmp_path):
    run_script("jwn/all/L1", tmp_path)
    out_dir = tmp_path / "kernel_and_core" / "jwn" / "all" / "L1"
    record_path = out_dir / "find_kernel_and_core.run.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))

    graph_dir = SAMPLE_DIR / "jwn" / "all" / "L1"
    expected_inputs = {}
    for name in sorted(GRAPH_FILE_NAMES):
        file_bytes = (graph_dir / name).read_bytes()
        expected_inputs[f"jwn/all/L1/{name}"] = hashlib.sha256(file_bytes).hexdigest()
    assert record["inputs"] == expected_inputs
    assert list(record["inputs"]) == sorted(expected_inputs)
    assert record["script"] == "04_find_kernel_and_core.py"
    assert record["options"]["graph"] == "jwn/all/L1"


def test_the_same_graph_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    # Two separate processes, so that set and dict orders really differ.
    for graph_path in ["jwn/all/L1", "pwn/all/L0"]:
        for seed in ["0", "12345"]:
            run_script(graph_path, tmp_path / seed, seed)
        for name in ["kernel_nodes.tsv", "components.tsv", "sizes.tsv"]:
            first_path = tmp_path / "0" / "kernel_and_core" / graph_path / name
            second_path = tmp_path / "12345" / "kernel_and_core" / graph_path / name
            assert first_path.read_bytes() == second_path.read_bytes()


def test_a_graph_that_is_not_one_of_the_ten_stops_the_script(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as caught:
        run_script("jwn/first/L0", tmp_path)
    assert "not one of the graphs" in caught.value.stderr
    assert not (tmp_path / "kernel_and_core").exists()


def test_the_writers_make_the_folder_and_write_the_rows_in_order(tmp_path):
    # By hand: a Kernel of two nodes, given in file order, and the one
    # component they form.
    graph_id = parse_graph_path("jwn/all/L0")
    noun, verb = Node("犬", "n"), Node("吠える", "v")
    kernel = DefinitionGraph(
        graph_id, (noun, verb), (Edge(noun, verb), Edge(verb, noun))
    )
    out_dir = tmp_path / "new" / "folder"
    kernel_path = write_kernel_nodes(out_dir, kernel)
    components_path = write_components(out_dir, (kernel,))
    assert kernel_path.read_bytes() == "lemma\tpos\r\n犬\tn\r\n吠える\tv\r\n".encode()
    expected = "component\tlemma\tpos\r\n0\t犬\tn\r\n0\t吠える\tv\r\n".encode()
    assert components_path.read_bytes() == expected


def test_a_core_alone_has_no_other_component():
    # By hand: the mutual pair of the last test is the only component, so
    # the Core has 2 nodes and the largest other component 0; one sense
    # each, in two synsets.
    graph_id = parse_graph_path("jwn/all/L0")
    noun, verb = Node("犬", "n"), Node("吠える", "v")
    graph = DefinitionGraph(
        graph_id, (noun, verb), (Edge(noun, verb), Edge(verb, noun))
    )
    senses = (Sense(noun, "00000001-n"), Sense(verb, "00000002-v"))
    sizes = count_graph_sizes(graph, senses, graph, (graph,))
    assert sizes.core_node_count == 2
    assert sizes.largest_other_component_node_count == 0
    assert (sizes.definition_count, sizes.mutual_pair_count) == (2, 1)
