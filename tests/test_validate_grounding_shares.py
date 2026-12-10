"""Tests for scripts/grounding/03_validate_grounding_shares.py.

The validation script runs on a random graph of 120 nodes and 420 edges
(its Core has 115 nodes), with two subgraphs per small size range and one
per larger size range, compiled by numba in its own process as in the main
runs. The counts follow from the options and add up; two processes with
different hash seeds must write the same bytes.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from comparison_example import write_example_graph
from defgraph.common.file_io import read_tsv
from defgraph.graph.types import Sense
from defgraph.validation.validation_io import (
    DRAWS_HEADER,
    SUBGRAPHS_HEADER,
)
from random_graphs import make_random_graph

REPOSITORY = Path(__file__).resolve().parent.parent
SCRIPTS = REPOSITORY / "scripts"
OUTPUT_FILES = ("subgraphs.tsv", "nodes.tsv", "summary.tsv", "groups.tsv", "draws.tsv")
DRAW_OUTCOMES = ("without_path_back", "outside_open_ranges", "duplicates", "kept")


def run(script, options, hash_seed="0"):
    """Run a script compiled, in its own process, and return what it logged."""
    environment = dict(os.environ, PYTHONHASHSEED=hash_seed)
    environment.pop("NUMBA_DISABLE_JIT", None)
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *options],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    return result.stdout


def write_with_one_sense_per_node(processed_dir, graph):
    """Write a graph whose every node has one sense of its own."""
    senses = []
    for number, node in enumerate(graph.nodes):
        senses.append(Sense(node, f"{number + 1:08d}-n"))
    write_example_graph(processed_dir, graph, tuple(senses))


@pytest.fixture(name="processed_dir")
def fixture_processed_dir(tmp_path):
    """Write the random graph as pwn/all/L1."""
    processed_dir = tmp_path / "processed"
    write_with_one_sense_per_node(processed_dir, make_random_graph(4, 120, 420))
    return processed_dir


def validate(processed_dir, results_dir, hash_seed):
    """Run the validation with few subgraphs; return its output folder."""
    options = ["--graph", "pwn/all/L1", "--seed", "5"]
    options += ["--small-per-range", "2", "--mid-per-range", "1", "--workers", "1"]
    options += ["--processed-dir", str(processed_dir)]
    options += ["--results-dir", str(results_dir)]
    run("grounding/03_validate_grounding_shares.py", options, hash_seed)
    return results_dir / "validation" / "pwn" / "all" / "L1"


def test_the_validation_keeps_the_asked_subgraphs_and_the_same_bytes(
    processed_dir, tmp_path
):
    first_dir = validate(processed_dir, tmp_path / "first", "0")
    second_dir = validate(processed_dir, tmp_path / "second", "12345")
    for name in OUTPUT_FILES:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()
    # Two subgraphs in each of three small size ranges, one in each larger
    # one, listed by size range and then number.
    rows = read_tsv(first_dir / "subgraphs.tsv", SUBGRAPHS_HEADER)
    assert [(row[0], row[1]) for row in rows] == [
        ("6-9", "0"),
        ("6-9", "1"),
        ("10-12", "0"),
        ("10-12", "1"),
        ("13-16", "0"),
        ("13-16", "1"),
        ("20-29", "0"),
        ("30-44", "0"),
        ("45-60", "0"),
    ]
    for row in rows:
        smallest, largest = (int(part) for part in row[0].split("-"))
        assert smallest <= int(row[2]) <= largest
    # Every grown subgraph is counted once, by what became of it.
    counts = {}
    for draw, count_name, _, count in read_tsv(first_dir / "draws.tsv", DRAWS_HEADER):
        counts.setdefault(draw, {})
        counts[draw][count_name] = counts[draw].get(count_name, 0) + int(count)
    assert counts["small"]["kept"] == 6
    assert counts["mid"]["kept"] == 3
    for draw_counts in counts.values():
        outcomes = 0
        for count_name, count in draw_counts.items():
            if count_name in DRAW_OUTCOMES or count_name.startswith("skipped_"):
                outcomes += count
        assert outcomes == draw_counts["grown"]
