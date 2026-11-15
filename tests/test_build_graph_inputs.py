"""Tests for src/defgraph/build_graph/inputs_io.py and the analysis files.

They run on the tiny dictionaries of tiny_dictionaries.py, whose table
there gives the expected segments by hand.
"""

from defgraph.build_graph.analysis_io import (
    list_analysis_files,
    read_analyzed_segments,
    write_analyzed_segments,
    write_sudachi_config,
)
from defgraph.build_graph.inputs_io import list_segment_files, read_segments
from defgraph.graph.types import Segment
from tiny_dictionaries import write_raw_dir

FILE_WORDS = ["noun", "verb", "adj", "adv"]


def test_the_segments_of_synsets_without_a_sense_are_left_out(tmp_path):
    # wnjpn.db has a Japanese row for 00000004-n, which no Japanese sense
    # uses; every PWN synset has a sense.
    write_raw_dir(tmp_path)
    jwn_segments, _events = read_segments(tmp_path, "jwn")
    assert jwn_segments == (
        Segment("00000001-n", 0, "吠える動物"),
        Segment("00000002-n", 0, "生き物"),
        Segment("00000003-v", 0, "音を出す"),
    )
    pwn_segments, _events = read_segments(tmp_path, "pwn")
    assert [segment.synset for segment in pwn_segments] == [
        "00000001-n",
        "00000002-n",
        "00000003-v",
        "00000004-n",
        "00000005-a",
    ]


def test_the_files_of_the_segments_include_the_pwn_index_files(tmp_path):
    names = [path.name for path in list_segment_files(tmp_path, "pwn")]
    expected_names = []
    for kind in ["data", "index"]:
        for word in FILE_WORDS:
            expected_names.append(f"{kind}.{word}")
    assert names[0] == "wnjpn.db"
    assert sorted(names[1:]) == sorted(expected_names)
    assert [path.name for path in list_segment_files(tmp_path, "jwn")] == ["wnjpn.db"]


def test_the_analyzed_segments_are_read_back_as_written(tmp_path):
    segments = (Segment("00000001-n", 0, "a dog"), Segment("00000001-n", 2, "a pet"))
    write_analyzed_segments(tmp_path, segments)
    assert read_analyzed_segments(tmp_path) == segments


def test_the_sudachi_configuration_is_listed_for_jwn_only(tmp_path):
    path = write_sudachi_config(tmp_path, '{"a": 1}')
    assert path.read_bytes() == b'{"a": 1}\n'
    jwn_names = [path.name for path in list_analysis_files(tmp_path, "jwn")]
    pwn_names = [path.name for path in list_analysis_files(tmp_path, "pwn")]
    assert jwn_names == [*pwn_names, "sudachi_config.json"]
    assert pwn_names == [
        "tokens.tsv",
        "events.tsv",
        "segments.tsv",
        "analyze_definitions.run.json",
    ]
