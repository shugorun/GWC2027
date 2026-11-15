"""Tests for src/defgraph/build_graph/counts_io.py and the analysis readers' checks.

The counts are written by hand; the expected bytes follow the columns and
row order of docs/preprocessing.md §7 and the module's docstring.
"""

import json
from collections import Counter

import pytest

from defgraph.build_graph.analysis_io import (
    ANALYSIS_RUN_RECORD,
    list_stanza_files,
    read_analysis_inputs,
)
from defgraph.build_graph.counts_io import write_graph_counts
from defgraph.build_graph.graphs import GraphCounts


def test_the_three_count_files_have_their_columns_and_sorted_rows(tmp_path):
    graph_counts = GraphCounts(
        counts=Counter({"verb hints": 2, "fallback: surface key": 0}),
        fallbacks=Counter(
            {
                ("fallback: surface key", "data", "data", "n"): 1,
                ("fallback: morphy key", "geese", "goose", "n"): 3,
            }
        ),
        unmatched=Counter({("unmatched: no headword", "make", "", "VERB"): 2}),
    )
    write_graph_counts(tmp_path / "pwn" / "all" / "L1", graph_counts)
    out_dir = tmp_path / "pwn" / "all" / "L1"
    assert (out_dir / "counts.tsv").read_bytes() == (
        b"name\tvalue\r\nfallback: surface key\t0\r\nverb hints\t2\r\n"
    )
    assert (out_dir / "fallbacks.tsv").read_bytes() == (
        b"kind\tform\tlemma\tpos\tcount\r\n"
        b"fallback: morphy key\tgeese\tgoose\tn\t3\r\n"
        b"fallback: surface key\tdata\tdata\tn\t1\r\n"
    )
    assert (out_dir / "unmatched.tsv").read_bytes() == (
        b"reason\tform\tupos\tcount\r\nunmatched: no headword\tmake\tVERB\t2\r\n"
    )


def test_an_analysis_run_record_without_inputs_is_refused(tmp_path):
    (tmp_path / ANALYSIS_RUN_RECORD).write_text(json.dumps({"inputs": {}}), "utf-8")
    with pytest.raises(ValueError, match="no inputs"):
        read_analysis_inputs(tmp_path)
    record = {"inputs": {"stanza/en/pos.pt": "0" * 64}}
    (tmp_path / ANALYSIS_RUN_RECORD).write_text(json.dumps(record), "utf-8")
    assert read_analysis_inputs(tmp_path) == {"stanza/en/pos.pt": "0" * 64}


def test_a_stanza_folder_without_models_is_refused(tmp_path):
    (tmp_path / "en").mkdir()
    with pytest.raises(ValueError, match="no Stanza model"):
        list_stanza_files(tmp_path, "pwn")
    (tmp_path / "en" / "pos").mkdir()
    (tmp_path / "en" / "pos" / "model.pt").write_bytes(b"x")
    assert list_stanza_files(tmp_path, "pwn") == [
        tmp_path / "resources.json",
        tmp_path / "en" / "pos" / "model.pt",
    ]
