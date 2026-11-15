"""Read and write the files of a graph folder (docs/graph_format.md §3).

Writing a graph takes two calls: write_graph_files() deletes the manifest
and writes the five files, and write_manifest() writes the manifest last,
only after the checks of §4 have passed (the build runs them on the
records before it writes any file). Every reader first checks the
manifest and the folder, then reads a file line by line, checks the file-
properties as it goes, and finally compares the file's row count and
SHA-256 with the manifest. Every break raises GraphFileError. A broken
row names the file, the line and the property; a file without rows or
one that differs from the manifest names the file, a broken manifest
names graph.json, and a folder holding another file names the folder.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from defgraph.common.file_io import partial_path
from defgraph.graph.types import (
    FORMAT_VERSION,
    DefinitionGraph,
    Edge,
    GraphId,
    GraphParts,
    Mention,
    Node,
    RecordError,
    Segment,
    Sense,
    format_graph_path,
    get_edge_sort_key,
    get_graph_dir,
    get_mention_sort_key,
    get_node_sort_key,
    get_segment_sort_key,
    get_sense_sort_key,
    parse_pos,
)

MANIFEST_NAME = "graph.json"
NODES_FILE = "nodes.tsv"
EDGES_FILE = "edges.tsv"
SENSES_FILE = "senses.tsv"
SEGMENTS_FILE = "segments.tsv"
MENTIONS_FILE = "mentions.tsv"
FILE_NAMES = (NODES_FILE, EDGES_FILE, SENSES_FILE, SEGMENTS_FILE, MENTIONS_FILE)
HEADERS: dict[str, tuple[str, ...]] = {
    NODES_FILE: ("lemma", "pos"),
    EDGES_FILE: ("source_lemma", "source_pos", "target_lemma", "target_pos"),
    SENSES_FILE: ("lemma", "pos", "synset"),
    SEGMENTS_FILE: ("synset", "segment_index", "segment"),
    MENTIONS_FILE: (
        "synset",
        "segment_index",
        "start",
        "end",
        "surface",
        "lemma",
        "pos",
    ),
}

_BYTE_ORDER_MARK = b"\xef\xbb\xbf"
_LINE_END = b"\r\n"
_NUMBER_FORM = re.compile(r"0|[1-9][0-9]*")


class GraphFileError(ValueError):
    """A graph folder that breaks docs/graph_format.md; the message says where."""


@dataclass(frozen=True, slots=True)
class FileSummary:
    """What the manifest says about one file: its rows below the header."""

    row_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Manifest:
    """The content of graph.json."""

    format_version: int
    graph: str
    run_record: str | None
    files: dict[str, FileSummary]


# ------------------------------------------------------------------ writing


def remove_manifest(processed_dir: Path, graph_id: GraphId) -> None:
    """Delete a graph's manifest, so that no reader accepts its folder.

    A build deletes the manifests of all the graphs it writes before it
    writes any file, so that a run stopped half-way never leaves graphs of
    two runs that readers accept side by side.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.
    """
    graph_dir = get_graph_dir(processed_dir, graph_id)
    (graph_dir / MANIFEST_NAME).unlink(missing_ok=True)


def write_graph_files(processed_dir: Path, parts: GraphParts) -> None:
    """Write a graph's five files, after deleting its manifest.

    Deleting the manifest first means that, until write_manifest() runs
    after the checks, no reader accepts the folder.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph, such as data/processed.
    parts
        The graph's records, in file order (GraphParts guarantees it).
    """
    graph_dir = get_graph_dir(processed_dir, parts.graph.graph_id)
    graph_dir.mkdir(parents=True, exist_ok=True)
    (graph_dir / MANIFEST_NAME).unlink(missing_ok=True)
    _write_rows(graph_dir / NODES_FILE, _make_node_rows(parts.graph.nodes))
    _write_rows(graph_dir / EDGES_FILE, _make_edge_rows(parts.graph.edges))
    _write_rows(graph_dir / SENSES_FILE, _make_sense_rows(parts.senses))
    _write_rows(graph_dir / SEGMENTS_FILE, _make_segment_rows(parts.segments))
    _write_rows(graph_dir / MENTIONS_FILE, _make_mention_rows(parts.mentions))


def write_manifest(
    processed_dir: Path, graph_id: GraphId, run_record_name: str | None
) -> None:
    """Write graph.json for a graph whose files have passed the checks.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.
    run_record_name
        The file name of the run record in the graph's folder, or None for
        a graph written by hand for the tests.

    Raises
    ------
    GraphFileError
        If the folder holds a file it should not, or the run record named
        is not a file of the folder spelled exactly as the folder lists it
        (the name of one of the five files or of the manifest is no run
        record).
    """
    graph_dir = get_graph_dir(processed_dir, graph_id)
    allowed_names = _list_graph_file_names(run_record_name)
    allowed_names.add(MANIFEST_NAME)  # an older manifest is replaced
    _check_folder_holds_only(graph_dir, allowed_names)
    if run_record_name is not None and not _has_run_record(graph_dir, run_record_name):
        message = f"{graph_dir}: {run_record_name!r} names no run record of the folder"
        raise GraphFileError(message)
    files = {}
    for name in FILE_NAMES:
        summary = _summarize_file(graph_dir / name)
        files[name] = {"rows": summary.row_count, "sha256": summary.sha256}
    content = {
        "files": files,
        "format_version": FORMAT_VERSION,
        "graph": format_graph_path(graph_id),
        "run_record": run_record_name,
    }
    text = json.dumps(content, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    manifest_path = graph_dir / MANIFEST_NAME
    partial_path(manifest_path).write_text(text, encoding="utf-8", newline="\n")
    partial_path(manifest_path).replace(manifest_path)


def _write_rows(path: Path, rows: Iterable[list[str]]) -> None:
    """Write a header and rows as UTF-8 TSV with CRLF, never quoting a value."""
    with partial_path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(
            file, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\r\n"
        )
        writer.writerow(HEADERS[path.name])
        for row in rows:
            writer.writerow(row)
    partial_path(path).replace(path)


def _make_node_rows(nodes: tuple[Node, ...]) -> Iterator[list[str]]:
    for node in nodes:
        yield [node.lemma, node.pos]


def _make_edge_rows(edges: tuple[Edge, ...]) -> Iterator[list[str]]:
    for edge in edges:
        yield [edge.source.lemma, edge.source.pos, edge.target.lemma, edge.target.pos]


def _make_sense_rows(senses: tuple[Sense, ...]) -> Iterator[list[str]]:
    for sense in senses:
        yield [sense.node.lemma, sense.node.pos, sense.synset]


def _make_segment_rows(segments: tuple[Segment, ...]) -> Iterator[list[str]]:
    for segment in segments:
        yield [segment.synset, str(segment.segment_index), segment.segment]


def _make_mention_rows(mentions: tuple[Mention, ...]) -> Iterator[list[str]]:
    for mention in mentions:
        yield [
            mention.synset,
            str(mention.segment_index),
            str(mention.start),
            str(mention.end),
            mention.surface,
            mention.node.lemma,
            mention.node.pos,
        ]


def _summarize_file(path: Path) -> FileSummary:
    """Count the rows below the header and hash the bytes of one file."""
    digest = hashlib.sha256()
    line_count = 0
    with path.open("rb") as file:
        for line in file:
            digest.update(line)
            line_count += 1
    return FileSummary(row_count=line_count - 1, sha256=digest.hexdigest())


# ------------------------------------------------------------------ manifest


def read_manifest(processed_dir: Path, graph_id: GraphId) -> Manifest:
    """Read a graph's manifest and check its folder.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    Manifest
        The manifest, after checking that it is there, that its version
        and graph are the expected ones, that it has the key run_record and
        that the run record it names is a file of the folder spelled exactly
        as the folder lists it, that it describes the five files, and that
        the folder holds nothing else.

    Raises
    ------
    GraphFileError
        If any of that fails.
    """
    graph_dir = get_graph_dir(processed_dir, graph_id)
    path = graph_dir / MANIFEST_NAME
    if not path.is_file():
        message = f"{path}: missing, so the graph was not written to the end"
        raise GraphFileError(message)
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        message = f"{path}: not JSON"
        raise GraphFileError(message) from error
    if not isinstance(content, dict):
        message = f"{path}: not a JSON object"
        raise GraphFileError(message)
    _require_value(path, content, "format_version", FORMAT_VERSION)
    _require_value(path, content, "graph", format_graph_path(graph_id))
    if "run_record" not in content:
        message = f"{path}: no run_record (a file name, or null)"
        raise GraphFileError(message)
    run_record = content["run_record"]
    if run_record is not None and not isinstance(run_record, str):
        message = f"{path}: run_record is neither a file name nor null"
        raise GraphFileError(message)
    if run_record is not None and not _has_run_record(graph_dir, run_record):
        message = f"{path}: {run_record!r} names no run record of the folder"
        raise GraphFileError(message)
    manifest = Manifest(
        format_version=FORMAT_VERSION,
        graph=format_graph_path(graph_id),
        run_record=run_record,
        files=_read_file_summaries(path, content.get("files")),
    )
    allowed_names = _list_graph_file_names(run_record)
    allowed_names.add(MANIFEST_NAME)
    _check_folder_holds_only(graph_dir, allowed_names)
    return manifest


def list_file_sha256(manifest: Manifest) -> dict[str, str]:
    """List the SHA-256 of each graph file, for the run record of a later stage.

    Parameters
    ----------
    manifest
        A graph's manifest, as read_manifest() returns it.

    Returns
    -------
    dict[str, str]
        The path of each of the five files, such as "jwn/all/L1/edges.tsv",
        -> its SHA-256 in the manifest, in the order of FILE_NAMES.
    """
    sha256_by_path = {}
    for name in FILE_NAMES:
        sha256_by_path[f"{manifest.graph}/{name}"] = manifest.files[name].sha256
    return sha256_by_path


def _require_value(
    path: Path, content: dict[str, object], key: str, expected_value: object
) -> None:
    """Raise GraphFileError unless the manifest holds `expected_value` under `key`."""
    if content.get(key) != expected_value:
        message = f"{path}: {key} is {content.get(key)!r}, not {expected_value!r}"
        raise GraphFileError(message)


def _has_run_record(graph_dir: Path, run_record_name: str) -> bool:
    """Tell whether the folder holds a run record of exactly that name.

    The name must be spelled exactly as the folder lists the file, so that
    a path, or another spelling that Windows reads as the same file
    (NODES.TSV, nodes.tsv.), does not pass. It must not be the name of one
    of the five files or of the manifest.
    """
    if run_record_name in FILE_NAMES or run_record_name == MANIFEST_NAME:
        return False
    for entry_path in graph_dir.iterdir():
        if entry_path.name == run_record_name and entry_path.is_file():
            return True
    return False


def _read_file_summaries(path: Path, files: object) -> dict[str, FileSummary]:
    """Read the "files" part of a manifest: one summary for each of the five files."""
    if not isinstance(files, dict) or sorted(files) != sorted(FILE_NAMES):
        message = f"{path}: files must describe exactly {', '.join(FILE_NAMES)}"
        raise GraphFileError(message)
    summaries = {}
    for name in FILE_NAMES:
        file_entry = files[name]
        is_dict = isinstance(file_entry, dict)
        row_count = file_entry.get("rows") if is_dict else None
        sha256 = file_entry.get("sha256") if is_dict else None
        if not isinstance(row_count, int) or not isinstance(sha256, str):
            message = f"{path}: {name} needs a row count and a SHA-256"
            raise GraphFileError(message)
        summaries[name] = FileSummary(row_count=row_count, sha256=sha256)
    return summaries


def _list_graph_file_names(run_record: str | None) -> set[str]:
    """Return the names of the five files and of the run record, if any."""
    names = set(FILE_NAMES)
    if run_record is not None:
        names.add(run_record)
    return names


def _check_folder_holds_only(graph_dir: Path, allowed_names: set[str]) -> None:
    """Raise GraphFileError if the folder holds anything but the allowed names."""
    for entry_path in sorted(graph_dir.iterdir()):
        if entry_path.name not in allowed_names:
            message = (
                f"{graph_dir}: holds {entry_path.name}, which a graph folder may not"
            )
            raise GraphFileError(message)


# ------------------------------------------------------------------ reading


def read_graph(processed_dir: Path, graph_id: GraphId) -> DefinitionGraph:
    """Read a graph's nodes and edges.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    DefinitionGraph
        The nodes and edges in file order. An edge's source is used to
        define its target. Each node is one object, shared by the edges.
    """
    manifest = read_manifest(processed_dir, graph_id)
    graph_dir = get_graph_dir(processed_dir, graph_id)
    node_cache = _NodeCache()
    nodes = _read_nodes(graph_dir, manifest, node_cache)
    edges = _read_edges(graph_dir, manifest, node_cache, nodes)
    return DefinitionGraph(graph_id, nodes, edges)


def read_graph_parts(processed_dir: Path, graph_id: GraphId) -> GraphParts:
    """Read all five files of a graph.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    GraphParts
        Every record in file order. Each node and each synset name is one
        object, shared by every record that holds it, so millions of
        mentions do not hold millions of copies.
    """
    manifest = read_manifest(processed_dir, graph_id)
    graph_dir = get_graph_dir(processed_dir, graph_id)
    node_cache = _NodeCache()
    nodes = _read_nodes(graph_dir, manifest, node_cache)
    edges = _read_edges(graph_dir, manifest, node_cache, nodes)
    graph = DefinitionGraph(graph_id, nodes, edges)
    senses = _read_senses(graph_dir, manifest, node_cache)
    segments = _read_segments(graph_dir, manifest)
    mentions = _read_mentions(graph_dir, manifest, node_cache)
    return GraphParts(graph, senses, segments, mentions)


def read_senses(processed_dir: Path, graph_id: GraphId) -> tuple[Sense, ...]:
    """Read a graph's senses.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    tuple[Sense, ...]
        The senses in file order.
    """
    manifest = read_manifest(processed_dir, graph_id)
    graph_dir = get_graph_dir(processed_dir, graph_id)
    return _read_senses(graph_dir, manifest, _NodeCache())


def read_segments(processed_dir: Path, graph_id: GraphId) -> tuple[Segment, ...]:
    """Read a graph's segments.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    tuple[Segment, ...]
        The segments in file order.
    """
    manifest = read_manifest(processed_dir, graph_id)
    return _read_segments(get_graph_dir(processed_dir, graph_id), manifest)


def read_mentions(processed_dir: Path, graph_id: GraphId) -> tuple[Mention, ...]:
    """Read a graph's mentions.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph.
    graph_id
        The graph.

    Returns
    -------
    tuple[Mention, ...]
        The mentions in file order.
    """
    manifest = read_manifest(processed_dir, graph_id)
    graph_dir = get_graph_dir(processed_dir, graph_id)
    return _read_mentions(graph_dir, manifest, _NodeCache())


class _NodeCache:
    """Hands out one Node object per (lemma, pos).

    Synset names are shared by sys.intern where they are read.
    """

    def __init__(self) -> None:
        self.nodes: dict[tuple[str, str], Node] = {}

    def get_node(self, lemma: str, pos: str) -> Node:
        """Return the node for a lemma and part of speech, made once."""
        key = (lemma, pos)
        if key not in self.nodes:
            self.nodes[key] = Node(sys.intern(lemma), parse_pos(pos))
        return self.nodes[key]


def _read_nodes(
    graph_dir: Path, manifest: Manifest, cache: _NodeCache
) -> tuple[Node, ...]:
    path = graph_dir / NODES_FILE
    nodes = []
    previous: tuple[str, str] | None = None
    for line_number, values in _read_lines(path, manifest.files[NODES_FILE]):
        try:
            node = cache.get_node(values[0], values[1])
        except ValueError as error:
            raise _make_value_error(path, line_number, error) from error
        key = get_node_sort_key(node)
        if previous is not None and not previous < key:
            raise _make_order_error(path, line_number)
        previous = key
        nodes.append(node)
    return tuple(nodes)


def _read_edges(
    graph_dir: Path, manifest: Manifest, cache: _NodeCache, nodes: tuple[Node, ...]
) -> tuple[Edge, ...]:
    """Read edges.tsv, checking that both ends of each edge are nodes (record-4).

    DefinitionGraph checks record-4 too, but only here is the line known.
    """
    path = graph_dir / EDGES_FILE
    node_set = set(nodes)
    edges = []
    previous: tuple[str, str, str, str] | None = None
    for line_number, values in _read_lines(path, manifest.files[EDGES_FILE]):
        try:
            source = cache.get_node(values[0], values[1])
            edge = Edge(source, cache.get_node(values[2], values[3]))
        except ValueError as error:
            raise _make_value_error(path, line_number, error) from error
        if edge.source not in node_set or edge.target not in node_set:
            message = f"{path}:{line_number}: {edge} joins a missing node (record-4)"
            raise GraphFileError(message)
        key = get_edge_sort_key(edge)
        if previous is not None and not previous < key:
            raise _make_order_error(path, line_number)
        previous = key
        edges.append(edge)
    return tuple(edges)


def _read_senses(
    graph_dir: Path, manifest: Manifest, cache: _NodeCache
) -> tuple[Sense, ...]:
    path = graph_dir / SENSES_FILE
    senses = []
    previous: tuple[str, str, str] | None = None
    for line_number, values in _read_lines(path, manifest.files[SENSES_FILE]):
        try:
            sense = Sense(cache.get_node(values[0], values[1]), sys.intern(values[2]))
        except ValueError as error:
            raise _make_value_error(path, line_number, error) from error
        key = get_sense_sort_key(sense)
        if previous is not None and not previous < key:
            raise _make_order_error(path, line_number)
        previous = key
        senses.append(sense)
    return tuple(senses)


def _read_segments(graph_dir: Path, manifest: Manifest) -> tuple[Segment, ...]:
    path = graph_dir / SEGMENTS_FILE
    segments = []
    previous: tuple[str, int] | None = None
    for line_number, values in _read_lines(path, manifest.files[SEGMENTS_FILE]):
        try:
            segment = Segment(
                sys.intern(values[0]), _parse_number(values[1]), values[2]
            )
        except ValueError as error:
            raise _make_value_error(path, line_number, error) from error
        key = get_segment_sort_key(segment)
        if previous is not None and not previous < key:
            raise _make_order_error(path, line_number)
        previous = key
        segments.append(segment)
    return tuple(segments)


def _read_mentions(
    graph_dir: Path, manifest: Manifest, cache: _NodeCache
) -> tuple[Mention, ...]:
    path = graph_dir / MENTIONS_FILE
    mentions = []
    previous: tuple[str, int, int] | None = None
    for line_number, values in _read_lines(path, manifest.files[MENTIONS_FILE]):
        try:
            mention = _make_mention(values, cache)
        except ValueError as error:
            raise _make_value_error(path, line_number, error) from error
        key = get_mention_sort_key(mention)
        if previous is not None and not previous < key:
            raise _make_order_error(path, line_number)
        previous = key
        mentions.append(mention)
    return tuple(mentions)


def _make_mention(values: list[str], cache: _NodeCache) -> Mention:
    """Make a Mention from the values of one row of mentions.tsv."""
    return Mention(
        synset=sys.intern(values[0]),
        segment_index=_parse_number(values[1]),
        start=_parse_number(values[2]),
        end=_parse_number(values[3]),
        surface=values[4],
        node=cache.get_node(values[5], values[6]),
    )


def _parse_number(value: str) -> int:
    """Read a number written without a sign or leading zeros (file-4)."""
    if _NUMBER_FORM.fullmatch(value) is None:
        message = f"not a number in the form of the files: {value!r}"
        raise ValueError(message)
    return int(value)


def _make_value_error(
    path: Path, line_number: int, error: ValueError
) -> GraphFileError:
    """Name a row whose record breaks a record- property, or else file-4."""
    if isinstance(error, RecordError):
        return GraphFileError(f"{path}:{line_number}: {error}")
    return GraphFileError(f"{path}:{line_number}: {error} (file-4)")


def _make_order_error(path: Path, line_number: int) -> GraphFileError:
    """Name a row that does not come strictly after the one before (file-5)."""
    return GraphFileError(f"{path}:{line_number}: out of order or repeated (file-5)")


def _read_lines(path: Path, summary: FileSummary) -> Iterator[tuple[int, list[str]]]:
    """Yield the line number and values of every row below the header.

    The header and every line are checked as they are read (file-1 to
    file-3). At the end the rows (file-6) and the bytes are compared with
    the manifest.
    """
    header = HEADERS[path.name]
    digest = hashlib.sha256()
    has_header = False
    row_count = 0
    with path.open("rb") as file:
        for line_number, line in enumerate(file, start=1):
            digest.update(line)
            values = _split_line(path, line_number, line)
            if line_number == 1:
                _check_header(path, values, header)
                has_header = True
                continue
            if len(values) != len(header):
                count = len(values)
                message = f"{path}:{line_number}: {count} values (file-3)"
                raise GraphFileError(message)
            row_count += 1
            yield line_number, values
    if not has_header:
        message = f"{path}: empty, without even the header (file-2)"
        raise GraphFileError(message)
    _check_against_manifest(path, row_count, digest.hexdigest(), summary)


def _split_line(path: Path, line_number: int, line: bytes) -> list[str]:
    """Check one line's encoding and end, and split it at its tabs (file-1)."""
    if line_number == 1 and line.startswith(_BYTE_ORDER_MARK):
        message = f"{path}:1: starts with a byte order mark (file-1)"
        raise GraphFileError(message)
    if not line.endswith(_LINE_END):
        message = f"{path}:{line_number}: does not end in CRLF (file-1)"
        raise GraphFileError(message)
    try:
        text = line[: -len(_LINE_END)].decode("utf-8")
    except UnicodeDecodeError as error:
        message = f"{path}:{line_number}: not UTF-8 (file-1)"
        raise GraphFileError(message) from error
    return text.split("\t")


def _check_header(path: Path, values: list[str], header: tuple[str, ...]) -> None:
    """Raise GraphFileError unless the first line is the file's header (file-2)."""
    if tuple(values) != header:
        message = f"{path}:1: the header is not {chr(9).join(header)!r} (file-2)"
        raise GraphFileError(message)


def _check_against_manifest(
    path: Path, row_count: int, sha256: str, summary: FileSummary
) -> None:
    """Raise GraphFileError for an empty file or one the manifest does not describe."""
    if row_count == 0:
        message = f"{path}: no row below the header (file-6)"
        raise GraphFileError(message)
    if row_count != summary.row_count or sha256 != summary.sha256:
        message = f"{path}: differs from {MANIFEST_NAME} (rows or SHA-256)"
        raise GraphFileError(message)
