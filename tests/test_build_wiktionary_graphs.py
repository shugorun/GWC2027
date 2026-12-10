"""Tests for scripts/graphs/03_build_wiktionary_graphs.py and the Wiktionary analysis.

The build runs on the tiny dump and the hand-made analysis of
tiny_wiktionary.py, after the tiny PWN graphs are built. Its expected
graphs and counts are worked out by hand in the comments. The test marked
needs_data runs graphs/01_analyze_definitions.py on the tiny dump with the real
Stanza models.
"""

import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from defgraph.build_graph.analysis_io import ANALYSIS_RUN_RECORD, get_analysis_dir
from defgraph.build_graph.matching import make_headwords
from defgraph.build_graph.mentions import find_mentions, find_mentions_in_chunks
from defgraph.graph.graph_io import read_graph
from defgraph.graph.types import Edge, Node, parse_graph_path
from tiny_analysis import make_segments, make_tokens
from tiny_wiktionary import (
    DUMP_RECORDS,
    REPOSITORY,
    SEGMENT_BY_SYNSET,
    TOKEN_ROWS,
    english,
    rerun_wiktionary_build,
    run_wiktionary_build,
    write_dump,
)

ANALYZE_SCRIPT = REPOSITORY / "scripts" / "graphs" / "01_analyze_definitions.py"
STANZA_DIR = REPOSITORY / "data" / "raw" / "stanza"
ANIMAL, DOG, HOT_DOG = Node("animal", "n"), Node("dog", "n"), Node("hot_dog", "n")
PUPPY, BARK = Node("puppy", "n"), Node("bark", "v")


def read_rows(path):
    return path.read_bytes().decode("utf-8").split("\r\n")[:-1]


def test_the_six_graphs_have_the_hand_worked_nodes_and_edges(tmp_path):
    run_wiktionary_build(tmp_path)
    processed_dir = tmp_path / "processed"
    # By hand from tiny_wiktionary.py. Mentions: animal and barks in
    # 00000002-n (dog); "hot dog" in 00000003-n (dog) at L1, where at L0
    # only dog is a headword, which is dog's own sense, so no edge; dog in
    # 00000005-n (puppy) and in 00000006-v (bark). The tiny PWN has dog,
    # animal, bark (v), hot_dog and hot; pwn/shared keeps dog, animal and
    # bark (the synsets with a JWN sense).
    all_edges = (
        Edge(ANIMAL, DOG),
        Edge(DOG, PUPPY),
        Edge(DOG, BARK),
        Edge(HOT_DOG, DOG),
        Edge(BARK, DOG),
    )
    expected = {
        "wkt/all/L1": ((ANIMAL, DOG, HOT_DOG, PUPPY, BARK), all_edges),
        "wkt/pwn_all/L1": (
            (ANIMAL, DOG, HOT_DOG, BARK),
            (Edge(ANIMAL, DOG), Edge(DOG, BARK), Edge(HOT_DOG, DOG), Edge(BARK, DOG)),
        ),
        "wkt/pwn_shared/L1": (
            (ANIMAL, DOG, BARK),
            (Edge(ANIMAL, DOG), Edge(DOG, BARK), Edge(BARK, DOG)),
        ),
    }
    for path, (nodes, edges) in expected.items():
        graph = read_graph(processed_dir, parse_graph_path(path))
        assert (graph.nodes, graph.edges) == (nodes, edges)
        # L0 has the same nodes and lacks only the edge from "hot dog".
        l0_graph = read_graph(processed_dir, parse_graph_path(path[:-1] + "0"))
        l0_edges = tuple(edge for edge in edges if edge != Edge(HOT_DOG, DOG))
        assert (l0_graph.nodes, l0_graph.edges) == (nodes, l0_edges)


def test_matching_in_chunks_gives_what_matching_at_once_gives():
    # Invariant: each segment is matched on its own, so any chunk size gives
    # the same mentions and events, in the same order.
    segments = make_segments(SEGMENT_BY_SYNSET)
    tokens = make_tokens(TOKEN_ROWS, SEGMENT_BY_SYNSET)
    nodes = [ANIMAL, DOG, HOT_DOG, PUPPY, BARK]
    headwords = make_headwords("en", nodes, {"n": {}, "v": {}, "a": {}, "r": {}})
    for matching in ["L0", "L1"]:
        expected = find_mentions(segments, tokens, headwords, matching)
        assert expected[0]
        for chunk_size in [1, 2, 4, 6, 100]:
            found = find_mentions_in_chunks(
                segments, iter(tokens), headwords, matching, chunk_size
            )
            assert found == expected


def test_matching_in_chunks_stops_at_a_token_after_the_last_segment():
    segments = make_segments(SEGMENT_BY_SYNSET)
    tokens = make_tokens(TOKEN_ROWS, SEGMENT_BY_SYNSET)
    stray = replace(tokens[-1], synset="00000009-v")
    headwords = make_headwords("en", [DOG], {"n": {}, "v": {}, "a": {}, "r": {}})
    with pytest.raises(ValueError, match="after the last segment"):
        find_mentions_in_chunks(segments, [*tokens, stray], headwords, "L1", 2)


def test_the_counts_of_reading_the_dump_are_written(tmp_path):
    run_wiktionary_build(tmp_path)
    reading_dir = tmp_path / "results" / "build_graph" / "wkt"
    # By hand: 7 English entries (chien is French); senses 2+1+1+1+1+1+1 = 8
    # = 6 kept + dogs (form-of) + of (prep); every other count is 0.
    assert read_rows(reading_dir / "counts.tsv") == [
        "name\tvalue",
        "definitions stripped\t0",
        "definitions with characters made spaces\t0",
        "definitions with double quotes removed\t0",
        "entries read\t7",
        "senses dropped: alt-of\t0",
        "senses dropped: form-of\t1",
        "senses dropped: no definition\t0",
        "senses dropped: part of speech prep\t1",
        "senses dropped: title not a lemma\t0",
        "senses kept\t6",
        "senses read\t8",
        "titles spelled like another title\t0",
    ]
    assert (reading_dir / "build_wiktionary_graphs.run.json").exists()


def test_the_page_title_of_every_sense_is_written(tmp_path):
    run_wiktionary_build(tmp_path)
    reading_dir = tmp_path / "results" / "build_graph" / "wkt"
    # By hand, from the table of tiny_wiktionary.py: no entry there has an
    # original_title, so each synset gets the page title its entry's word
    # names, and the page of hot_dog is "hot dog", with a space.
    assert read_rows(reading_dir / "titles.tsv") == [
        "synset\ttitle",
        "00000001-n\tanimal",
        "00000002-n\tdog",
        "00000003-n\tdog",
        "00000004-n\thot dog",
        "00000005-n\tpuppy",
        "00000006-v\tbark",
    ]


def test_a_wiktionary_selection_counts_the_mentions_it_drops(tmp_path):
    run_wiktionary_build(tmp_path)
    results_dir = tmp_path / "results" / "build_graph" / "wkt"
    # By hand: pwn_shared keeps dog's sense 00000003-n but not hot_dog, so
    # "hot dog" there is dropped at L1; at L0 that segment's mention is dog,
    # which is kept. pwn_all keeps every headword mentioned in its segments.
    name = "mentions dropped: headword not a node"
    assert f"{name}\t1" in read_rows(results_dir / "pwn_shared" / "L1" / "counts.tsv")
    assert f"{name}\t0" in read_rows(results_dir / "pwn_shared" / "L0" / "counts.tsv")
    assert f"{name}\t0" in read_rows(results_dir / "pwn_all" / "L1" / "counts.tsv")


def test_the_build_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    for seed in ["0", "12345"]:
        run_wiktionary_build(tmp_path / seed, seed)
    first_files = {}
    for path in sorted((tmp_path / "0").rglob("*")):
        if path.is_file() and not path.name.endswith(".run.json"):
            first_files[path.relative_to(tmp_path / "0")] = path.read_bytes()
    wiktionary_files = [path for path in first_files if "wkt" in path.parts]
    assert len(wiktionary_files) > 40
    for relative_path, file_bytes in first_files.items():
        assert (tmp_path / "12345" / relative_path).read_bytes() == file_bytes


def test_the_build_refuses_an_analysis_of_another_dump(tmp_path):
    run_wiktionary_build(tmp_path)
    graph_json = tmp_path / "processed" / "wkt" / "all" / "L1" / "graph.json"
    manifest_before = graph_json.read_bytes()
    changed_records = [*DUMP_RECORDS, english("cat", "noun", {"glosses": ["A pet."]})]
    write_dump(tmp_path / "raw", changed_records)
    result = rerun_wiktionary_build(tmp_path, check=False)
    assert result.returncode != 0
    assert "the Wiktionary analysis read another" in result.stderr
    # The graphs of the first run are left as they were.
    assert graph_json.read_bytes() == manifest_before


def run_wiktionary_analysis(folder, seed):
    """Run graphs/01_analyze_definitions.py on the tiny dump with the real models."""
    write_dump(folder / "raw")
    environment = dict(os.environ, PYTHONHASHSEED=seed)
    command = [
        sys.executable,
        str(ANALYZE_SCRIPT),
        "--dictionary",
        "wkt",
        "--raw-dir",
        str(folder / "raw"),
        "--stanza-dir",
        str(STANZA_DIR),
        "--results-dir",
        str(folder / "results"),
        "--thread-count",
        "1",
    ]
    subprocess.run(command, capture_output=True, text=True, check=True, env=environment)
    return get_analysis_dir(folder / "results", "wkt")


@pytest.mark.needs_data
def test_the_wiktionary_analysis_gives_the_same_bytes_and_no_verb_hint(tmp_path):
    first_dir = run_wiktionary_analysis(tmp_path / "0", "0")
    second_dir = run_wiktionary_analysis(tmp_path / "12345", "12345")
    for name in ["segments.tsv", "tokens.tsv", "events.tsv"]:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()
    record = json.loads((first_dir / ANALYSIS_RUN_RECORD).read_text("utf-8"))
    assert any(path.endswith(".gz") for path in record["inputs"])
    # The verb segment keeps its own "To" as the first of its eight tokens
    # (To make the sound of a dog .), and no hint is recorded.
    token_rows = read_rows(first_dir / "tokens.tsv")
    verb_rows = [row for row in token_rows if row.startswith("00000006-v\t")]
    assert len(verb_rows) == 8
    assert verb_rows[0].split("\t")[5] == "To"
    assert not any("verb hints" in row for row in read_rows(first_dir / "events.tsv"))
