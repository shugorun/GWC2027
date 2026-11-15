"""Tests for src/defgraph/graph/graph_io.py on the sample graphs.

The sample graphs (tests/graph_sample, see its README) were written
without this code, so reading them and writing them back checks the reader
and the writer against bytes made by hand. Each rule of the files is then
broken in a copy of a sample graph, one rule at a time, and the reader
must name it. The expected counts are those of the README.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from defgraph.graph.graph_io import (
    FILE_NAMES,
    MANIFEST_NAME,
    GraphFileError,
    list_file_sha256,
    read_graph,
    read_graph_parts,
    read_manifest,
    read_mentions,
    read_segments,
    read_senses,
    remove_manifest,
    write_graph_files,
    write_manifest,
)
from defgraph.graph.types import (
    ALL_GRAPH_IDS,
    Node,
    format_graph_path,
    get_graph_dir,
    parse_graph_path,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"

# From the README: nodes, edges, senses, segments, mentions.
README_COUNTS = {
    "jwn/all/L0": (10, 15, 10, 10, 15),
    "jwn/all/L1": (10, 16, 10, 10, 15),
    "jwn/checked/L0": (7, 10, 7, 8, 12),
    "jwn/checked/L1": (7, 10, 7, 8, 11),
    "pwn/all/L0": (14, 22, 15, 16, 20),
    "pwn/all/L1": (14, 21, 15, 16, 19),
    "pwn/first/L0": (14, 21, 14, 15, 19),
    "pwn/first/L1": (14, 20, 14, 15, 18),
    "pwn/shared/L0": (9, 15, 9, 10, 14),
    "pwn/shared/L1": (9, 14, 9, 10, 13),
    "wkt/all/L0": (7, 7, 8, 8, 8),
    "wkt/all/L1": (7, 8, 8, 8, 8),
    "wkt/pwn_all/L0": (6, 6, 7, 7, 7),
    "wkt/pwn_all/L1": (6, 7, 7, 7, 7),
    "wkt/pwn_shared/L0": (4, 5, 5, 5, 6),
    "wkt/pwn_shared/L1": (4, 5, 5, 5, 5),
}


def test_every_sample_graph_reads_with_the_counts_of_its_readme():
    for graph_id in ALL_GRAPH_IDS:
        parts = read_graph_parts(SAMPLE_DIR, graph_id)
        counts = (
            len(parts.graph.nodes),
            len(parts.graph.edges),
            len(parts.senses),
            len(parts.segments),
            len(parts.mentions),
        )
        assert counts == README_COUNTS[format_graph_path(graph_id)]


def test_read_graph_gives_the_nodes_in_file_order():
    # By hand: parts of speech in the order a, n, r, v; so hot (a) comes
    # first and move (v) last in pwn/all.
    graph = read_graph(SAMPLE_DIR, parse_graph_path("pwn/all/L1"))
    assert graph.nodes[0] == Node("hot", "a")
    assert graph.nodes[-1] == Node("move", "v")
    assert len(graph.edges) == 21


def test_each_file_can_be_read_on_its_own():
    graph_id = parse_graph_path("jwn/checked/L1")
    assert len(read_senses(SAMPLE_DIR, graph_id)) == 7
    assert len(read_segments(SAMPLE_DIR, graph_id)) == 8
    mentions = read_mentions(SAMPLE_DIR, graph_id)
    assert len(mentions) == 11
    # 𠮟られた犬: 犬 is at 4, as Python counts characters.
    dog = [mention for mention in mentions if mention.synset == "00000060-v"]
    assert [(mention.start, mention.end, mention.surface) for mention in dog] == [
        (4, 5, "犬")
    ]


def test_the_records_of_one_graph_share_one_node_object_per_headword():
    parts = read_graph_parts(SAMPLE_DIR, parse_graph_path("jwn/all/L1"))
    node_objects = {}
    for node in parts.graph.nodes:
        node_objects[node] = node
    for sense in parts.senses:
        assert sense.node is node_objects[sense.node]
    for mention in parts.mentions:
        assert mention.node is node_objects[mention.node]
    for edge in parts.graph.edges:
        assert edge.source is node_objects[edge.source]


def test_the_sha256_list_of_a_manifest_names_each_file_by_its_graph_path():
    # Expected values: the SHA-256 of each sample file, computed here.
    graph_id = parse_graph_path("pwn/first/L1")
    sha256_by_path = list_file_sha256(read_manifest(SAMPLE_DIR, graph_id))
    expected = {}
    for name in FILE_NAMES:
        file_bytes = (get_graph_dir(SAMPLE_DIR, graph_id) / name).read_bytes()
        expected[f"pwn/first/L1/{name}"] = hashlib.sha256(file_bytes).hexdigest()
    assert sha256_by_path == expected
    assert list(sha256_by_path) == list(expected)


def test_a_graph_without_its_manifest_is_refused_and_removing_twice_is_fine(
    tmp_path,
):
    graph_id = parse_graph_path("jwn/all/L1")
    write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
    write_manifest(tmp_path, graph_id, None)
    read_graph(tmp_path, graph_id)
    remove_manifest(tmp_path, graph_id)
    remove_manifest(tmp_path, graph_id)
    assert not (get_graph_dir(tmp_path, graph_id) / MANIFEST_NAME).exists()
    with pytest.raises(GraphFileError):
        read_graph(tmp_path, graph_id)


def test_writing_a_sample_graph_back_gives_its_bytes(tmp_path):
    for graph_id in ALL_GRAPH_IDS:
        write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
        write_manifest(tmp_path, graph_id, None)
        for name in [*FILE_NAMES, MANIFEST_NAME]:
            written_path = get_graph_dir(tmp_path, graph_id) / name
            assert (
                written_path.read_bytes()
                == (get_graph_dir(SAMPLE_DIR, graph_id) / name).read_bytes()
            )


WRITE_TWO_GRAPHS = """
import sys
from pathlib import Path
from defgraph.graph.graph_io import read_graph_parts, write_graph_files, write_manifest
from defgraph.graph.types import parse_graph_path
sample_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
for path in ["jwn/all/L1", "pwn/all/L0"]:
    graph_id = parse_graph_path(path)
    write_graph_files(out_dir, read_graph_parts(sample_dir, graph_id))
    write_manifest(out_dir, graph_id, None)
"""


def test_the_same_graph_gives_the_same_bytes_whatever_the_hash_seed(tmp_path):
    # Two separate processes, so that set and dict orders really differ.
    out_dirs = []
    for seed in ["0", "12345"]:
        out_dir = tmp_path / seed
        environment = dict(os.environ, PYTHONHASHSEED=seed)
        subprocess.run(
            [sys.executable, "-c", WRITE_TWO_GRAPHS, str(SAMPLE_DIR), str(out_dir)],
            check=True,
            env=environment,
        )
        out_dirs.append(out_dir)
    for path in ["jwn/all/L1", "pwn/all/L0"]:
        graph_id = parse_graph_path(path)
        for name in [*FILE_NAMES, MANIFEST_NAME]:
            first_path = get_graph_dir(out_dirs[0], graph_id) / name
            second_path = get_graph_dir(out_dirs[1], graph_id) / name
            assert first_path.read_bytes() == second_path.read_bytes()


def copy_sample(tmp_path, path):
    """Copy one sample graph into a new processed folder; return its id and folder."""
    graph_id = parse_graph_path(path)
    graph_dir = get_graph_dir(tmp_path, graph_id)
    shutil.copytree(get_graph_dir(SAMPLE_DIR, graph_id), graph_dir)
    return graph_id, graph_dir


def update_manifest(graph_dir, name):
    """Write the new row count and SHA-256 of one file into graph.json."""
    data = (graph_dir / name).read_bytes()
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][name] = {
        "rows": data.count(b"\r\n") - 1,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def change_file(graph_dir, name, old, new):
    """Replace one place in a file's bytes, then keep the manifest in step."""
    data = (graph_dir / name).read_bytes()
    assert data.count(old) == 1, old
    (graph_dir / name).write_bytes(data.replace(old, new))
    update_manifest(graph_dir, name)


def change_manifest(graph_dir, key, value):
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[key] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_a_copied_sample_graph_reads_before_any_change(tmp_path):
    # The other side of every test below: the unchanged copy is accepted.
    graph_id, _ = copy_sample(tmp_path, "pwn/all/L1")
    assert len(read_graph_parts(tmp_path, graph_id).mentions) == 19


# Each change: the file, the bytes replaced, what the error says, and the
# property it names.
BROKEN_ROWS = [
    ("nodes.tsv", (b"lemma", b"\xef\xbb\xbflemma"), "byte order mark", "file-1"),
    ("nodes.tsv", (b"hot\ta\r\n", b"hot\ta\n"), "does not end in CRLF", "file-1"),
    ("nodes.tsv", (b"hot\ta\r\n", b"hot\xff\ta\r\n"), "not UTF-8", "file-1"),
    ("nodes.tsv", (b"lemma\tpos", b"lemma\tPOS"), "header", "file-2"),
    ("nodes.tsv", (b"hot\ta\r\n", b"hot\ta\tx\r\n"), "3 values", "file-3"),
    ("nodes.tsv", (b"hot\ta\r\n", b"hot\ts\r\n"), "unknown part of", "file-4"),
    ("segments.tsv", (b"\t2\t", b"\t02\t"), "not a number", "file-4"),
    ("segments.tsv", (b"\t2\t", b"\t+2\t"), "not a number", "file-4"),
    ("segments.tsv", (b"\tnot a hot", b"\t not a hot"), "whitespace", "file-4"),
    ("senses.tsv", (b"\t00000080-n", b"\t0000080-n"), "synset name", "file-4"),
    ("mentions.tsv", (b"\thot dog\t", b'\thot"dog\t'), "forbidden", "file-4"),
    ("senses.tsv", (b"\t00000080-n", b"\t00000080-v"), "part of", "record-1"),
    ("edges.tsv", (b"thing\tn\tdog", b"thing\tn\tthing"), "itself", "record-2"),
    ("mentions.tsv", (b"\t6\t13\thot", b"\t6\t12\thot"), "not 6 long", "record-3"),
    ("mentions.tsv", (b"\t6\t13\thot", b"\t13\t6\thot"), "ends before", "record-3"),
    # thing -> dog is the 15th edge of pwn/all/L1, so it is on line 16;
    # hot_dog -> dog is the 10th, on line 11. hot (n) and cat are no nodes,
    # and both changed edges stay in order (hot sorts before hot_dog).
    (
        "edges.tsv",
        (b"thing\tn\tdog", b"thing\tn\tcat"),
        r"edges\.tsv:16: .* joins a missing node",
        "record-4",
    ),
    (
        "edges.tsv",
        (b"hot_dog\tn\tdog\tn", b"hot\tn\tdog\tn"),
        r"edges\.tsv:11: .* joins a missing node",
        "record-4",
    ),
]


@pytest.mark.parametrize(("name", "change", "reason", "property_name"), BROKEN_ROWS)
def test_a_broken_value_or_line_is_named(tmp_path, name, change, reason, property_name):
    # Each change breaks one property, and the error names that property,
    # so a break of a record is never reported as a break of a value's form.
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    change_file(graph_dir, name, *change)
    with pytest.raises(GraphFileError, match=reason) as caught:
        read_graph_parts(tmp_path, graph_id)
    assert str(caught.value).endswith(f"({property_name})")


def test_rows_out_of_order_or_repeated_are_named(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    # animal and bark are the first two nouns; swap them.
    change_file(
        graph_dir, "nodes.tsv", b"animal\tn\r\nbark\tn\r\n", b"bark\tn\r\nanimal\tn\r\n"
    )
    with pytest.raises(GraphFileError, match=re.escape("nodes.tsv:4: out of order")):
        read_graph(tmp_path, graph_id)
    graph_id, graph_dir = copy_sample(tmp_path / "again", "pwn/all/L1")
    change_file(graph_dir, "nodes.tsv", b"animal\tn\r\n", b"animal\tn\r\nanimal\tn\r\n")
    with pytest.raises(GraphFileError, match="out of order or repeated"):
        read_graph(tmp_path / "again", graph_id)


def test_a_file_without_rows_is_named(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    (graph_dir / "mentions.tsv").write_bytes(
        b"synset\tsegment_index\tstart\tend\tsurface\tlemma\tpos\r\n"
    )
    update_manifest(graph_dir, "mentions.tsv")
    with pytest.raises(GraphFileError, match="no row below the header"):
        read_mentions(tmp_path, graph_id)


def test_a_file_without_even_the_header_is_named(tmp_path):
    # A file of 0 bytes lacks its header first, so file-2 is broken, not
    # file-6. The manifest is made to describe it (0 rows), so that only
    # the missing header can be reported.
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    (graph_dir / "mentions.tsv").write_bytes(b"")
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["mentions.tsv"] = {
        "rows": 0,
        "sha256": hashlib.sha256(b"").hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GraphFileError, match=re.escape("without even the header")):
        read_mentions(tmp_path, graph_id)


def test_a_file_that_differs_from_the_manifest_is_refused(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    assert read_graph(tmp_path, graph_id).nodes  # the bytes of the manifest: accepted
    data = (graph_dir / "edges.tsv").read_bytes()
    last_row = data.split(b"\r\n")[-2] + b"\r\n"
    (graph_dir / "edges.tsv").write_bytes(data[: -len(last_row)])
    with pytest.raises(GraphFileError, match=re.escape("differs from graph.json")):
        read_graph(tmp_path, graph_id)


def test_a_file_edited_in_place_is_refused_by_its_sha256(tmp_path):
    # One character of a segment changed: the same rows, other bytes. The
    # manifest is left as it was, so only the SHA-256 can tell.
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    data = (graph_dir / "segments.tsv").read_bytes()
    assert data.count(b"a tall plant with bark") == 1
    edited = data.replace(b"a tall plant with bark", b"a tall plant with bork")
    (graph_dir / "segments.tsv").write_bytes(edited)
    with pytest.raises(GraphFileError, match=re.escape("differs from graph.json")):
        read_segments(tmp_path, graph_id)


def test_a_manifest_with_a_wrong_row_count_alone_is_refused(tmp_path):
    # The bytes and their SHA-256 are right; only the count is one too high.
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["segments.tsv"]["rows"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GraphFileError, match=re.escape("differs from graph.json")):
        read_segments(tmp_path, graph_id)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("format_version", 2, "format_version"),
        ("graph", "jwn/all/L1", "graph"),
        ("run_record", 3, "run_record"),
        ("files", {"nodes.tsv": {"rows": 10, "sha256": "x"}}, "describe exactly"),
    ],
)
def test_a_manifest_for_another_format_or_graph_is_refused(
    tmp_path, key, value, reason
):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    change_manifest(graph_dir, key, value)
    with pytest.raises(GraphFileError, match=reason):
        read_manifest(tmp_path, graph_id)


def test_a_folder_without_a_manifest_or_with_a_broken_one_is_refused(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    (graph_dir / MANIFEST_NAME).write_text("{", encoding="utf-8")
    with pytest.raises(GraphFileError, match="not JSON"):
        read_graph(tmp_path, graph_id)
    (graph_dir / MANIFEST_NAME).write_text("[]", encoding="utf-8")
    with pytest.raises(GraphFileError, match="not a JSON object"):
        read_graph(tmp_path, graph_id)
    (graph_dir / MANIFEST_NAME).unlink()
    with pytest.raises(GraphFileError, match="missing"):
        read_graph(tmp_path, graph_id)


def test_a_folder_holding_another_file_is_refused(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    (graph_dir / "kernel_nodes.tsv").write_text("", encoding="utf-8")
    with pytest.raises(GraphFileError, match=re.escape("holds kernel_nodes.tsv")):
        read_graph(tmp_path, graph_id)


def test_writing_a_graph_deletes_its_manifest_until_it_is_checked(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
    assert not (graph_dir / MANIFEST_NAME).exists()
    with pytest.raises(GraphFileError, match="missing"):
        read_graph(tmp_path, graph_id)
    write_manifest(tmp_path, graph_id, None)
    assert len(read_graph(tmp_path, graph_id).nodes) == 10


def test_the_manifest_names_the_run_record_that_the_folder_holds(tmp_path):
    graph_id = parse_graph_path("jwn/all/L0")
    write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
    graph_dir = get_graph_dir(tmp_path, graph_id)
    with pytest.raises(GraphFileError, match="names no run record"):
        write_manifest(tmp_path, graph_id, "build.run.json")
    (graph_dir / "build.run.json").write_text("{}", encoding="utf-8")
    write_manifest(tmp_path, graph_id, "build.run.json")
    assert read_manifest(tmp_path, graph_id).run_record == "build.run.json"
    (graph_dir / "notes.txt").write_text("", encoding="utf-8")
    with pytest.raises(GraphFileError, match=re.escape("holds notes.txt")):
        write_manifest(tmp_path, graph_id, "build.run.json")


# Names that are no run record, though a file of that name or spelling
# exists: a graph file, the manifest, spellings that Windows reads as
# nodes.tsv, and a path to a real file one folder up.
NO_RUN_RECORD_NAMES = [
    "nodes.tsv",
    MANIFEST_NAME,
    "NODES.TSV",
    "nodes.tsv.",
    "nodes.tsv ",
    "../build.run.json",
]


@pytest.mark.parametrize("name", NO_RUN_RECORD_NAMES)
def test_a_graph_file_or_a_path_is_no_run_record(tmp_path, name):
    graph_id = parse_graph_path("jwn/all/L0")
    write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
    # A first manifest, so that graph.json really is in the folder.
    write_manifest(tmp_path, graph_id, None)
    (tmp_path / "jwn" / "all" / "build.run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(GraphFileError, match="names no run record"):
        write_manifest(tmp_path, graph_id, name)


def test_a_folder_is_no_run_record(tmp_path):
    # A folder named like a run record is refused on both sides; the other
    # side, a file of that name, is accepted in
    # test_the_manifest_names_the_run_record_that_the_folder_holds.
    graph_id = parse_graph_path("jwn/all/L0")
    write_graph_files(tmp_path, read_graph_parts(SAMPLE_DIR, graph_id))
    graph_dir = get_graph_dir(tmp_path, graph_id)
    write_manifest(tmp_path, graph_id, None)
    (graph_dir / "build.run.json").mkdir()
    with pytest.raises(GraphFileError, match="names no run record"):
        write_manifest(tmp_path, graph_id, "build.run.json")
    change_manifest(graph_dir, "run_record", "build.run.json")
    with pytest.raises(GraphFileError, match="names no run record"):
        read_manifest(tmp_path, graph_id)


@pytest.mark.parametrize("name", ["build.run.json", *NO_RUN_RECORD_NAMES])
def test_a_manifest_naming_a_run_record_not_in_the_folder_is_refused(tmp_path, name):
    # The other side, a run record that is there, is read in
    # test_the_manifest_names_the_run_record_that_the_folder_holds.
    # build.run.json is written one folder up, not in the graph folder.
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    (tmp_path / "jwn" / "all" / "build.run.json").write_text("{}", encoding="utf-8")
    change_manifest(graph_dir, "run_record", name)
    with pytest.raises(GraphFileError, match="names no run record"):
        read_manifest(tmp_path, graph_id)


def test_a_manifest_without_the_key_run_record_is_refused(tmp_path):
    # null is a value the writer writes; a missing key is not read as null.
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["run_record"] is None
    del manifest["run_record"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GraphFileError, match="no run_record"):
        read_manifest(tmp_path, graph_id)


# Two rows that follow each other, in each file whose rows are not nodes.
NEIGHBOR_ROWS = [
    ("edges.tsv", b"animal\tn\tdog\tn\r\n", b"animal\tn\tdomestic_dog\tn\r\n"),
    ("senses.tsv", b"animal\tn\t00000020-n\r\n", b"bark\tn\t00000070-n\r\n"),
    (
        "segments.tsv",
        b"00000010-n\t0\tan animal or anything that can move\r\n",
        b"00000020-n\t0\ta living thing that moves\r\n",
    ),
    (
        "mentions.tsv",
        b"00000010-n\t0\t3\t9\tanimal\tanimal\tn\r\n",
        b"00000010-n\t0\t31\t35\tmove\tmove\tv\r\n",
    ),
]


@pytest.mark.parametrize(("name", "first_row", "second_row"), NEIGHBOR_ROWS)
def test_two_rows_swapped_in_any_file_are_named(tmp_path, name, first_row, second_row):
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    change_file(graph_dir, name, first_row + second_row, second_row + first_row)
    with pytest.raises(GraphFileError, match="out of order"):
        read_graph_parts(tmp_path, graph_id)


# One row of each file whose rows are not nodes.
ROWS_TO_REPEAT = [(name, first_row) for name, first_row, _ in NEIGHBOR_ROWS]


@pytest.mark.parametrize(("name", "first_row"), ROWS_TO_REPEAT)
def test_a_row_written_twice_in_any_file_is_named(tmp_path, name, first_row):
    # The rows must come strictly one after the other: an equal row is as
    # wrong as one out of order (file-5).
    graph_id, graph_dir = copy_sample(tmp_path, "pwn/all/L1")
    change_file(graph_dir, name, first_row, first_row + first_row)
    with pytest.raises(GraphFileError, match="out of order or repeated"):
        read_graph_parts(tmp_path, graph_id)


def test_a_manifest_entry_without_a_sha256_is_refused(tmp_path):
    graph_id, graph_dir = copy_sample(tmp_path, "jwn/all/L0")
    manifest_path = graph_dir / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["files"]["edges.tsv"]["sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GraphFileError, match="needs a row count and a SHA-256"):
        read_manifest(tmp_path, graph_id)
