"""The records of a definition graph and the sixteen graphs (docs/graph_format.md).

Every record checks its own values when it is made (record-1 to record-3
and the value forms of file-4), and a DefinitionGraph checks record-4, so
a record or a graph that exists is valid on its own. The sort keys below
follow the row order of the files; records are kept in tuples in that
order, never in sets, so that every run meets them in the same order.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# The version of docs/graph_format.md this code follows. Every manifest
# carries it, and every reader checks it.
FORMAT_VERSION = 1


class RecordError(ValueError):
    """A record or a DefinitionGraph that breaks one of record-1 to record-4.

    Its message ends with the name of the property, so that a reader can
    tell it from a value that breaks the forms of file-4.
    """


Pos = Literal["n", "v", "a", "r"]
Dictionary = Literal["jwn", "pwn", "wkt"]
# The two WordNets: the dictionaries that scripts/graphs/02_build_graph.py reads.
WordNet = Literal["jwn", "pwn"]
SenseSelection = Literal["all", "first", "checked", "shared", "pwn_all", "pwn_shared"]
MultiTokenMatching = Literal["L0", "L1"]
# The language of a dictionary's definitions, as Stanza names it; it
# picks the rules that the analysis and the matching follow.
Language = Literal["en", "ja"]

PARTS_OF_SPEECH: tuple[Pos, ...] = ("n", "v", "a", "r")
DICTIONARIES: tuple[Dictionary, ...] = ("jwn", "pwn", "wkt")
WORDNETS: tuple[WordNet, ...] = ("jwn", "pwn")
MULTI_TOKEN_MATCHINGS: tuple[MultiTokenMatching, ...] = ("L0", "L1")
LANGUAGE_BY_DICTIONARY: dict[Dictionary, Language] = {
    "jwn": "ja",
    "pwn": "en",
    "wkt": "en",
}

# The sense selections each dictionary is built with (docs/graph_format.md §5).
SENSE_SELECTIONS: dict[Dictionary, tuple[SenseSelection, ...]] = {
    "jwn": ("all", "checked"),
    "pwn": ("all", "first", "shared"),
    "wkt": ("all", "pwn_all", "pwn_shared"),
}
# For each Wiktionary sense selection other than `all`, the PWN sense
# selection whose nodes it keeps (docs/graph_format.md §1).
PWN_SELECTION_KEPT_BY: dict[SenseSelection, SenseSelection] = {
    "pwn_all": "all",
    "pwn_shared": "shared",
}

_SYNSET_FORM = re.compile(r"[0-9]{8}-[nvar]")
# Tab, carriage return, line feed, the double quote and the other control
# characters (docs/graph_format.md §2).
_FORBIDDEN_CHARACTER = re.compile(
    r'["\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}]'
)


def parse_pos(value: str) -> Pos:
    """Read a part of speech, such as "n".

    Parameters
    ----------
    value
        The part of speech as written.

    Returns
    -------
    Pos
        The same part of speech.

    Raises
    ------
    ValueError
        If `value` is not one of "n", "v", "a" and "r".
    """
    for pos in PARTS_OF_SPEECH:
        if value == pos:
            return pos
    message = f"unknown part of speech: {value!r}"
    raise ValueError(message)


def parse_wordnet(value: str) -> WordNet:
    """Read the name of a WordNet, such as "jwn".

    Parameters
    ----------
    value
        The dictionary's name.

    Returns
    -------
    WordNet
        The same name.

    Raises
    ------
    ValueError
        If `value` is not "jwn" or "pwn", such as "wkt".
    """
    for wordnet in WORDNETS:
        if value == wordnet:
            return wordnet
    message = f"not a WordNet: {value!r}"
    raise ValueError(message)


def make_pwn_style_lemma(title: str) -> str:
    """Spell the title of a Wiktionary entry as PWN spells its lemmas.

    PWN's lemmas have no capital letter, no accent and no space, so a
    headword of both dictionaries gets one spelling (docs/graph_format.md
    §2). A letter without a canonical decomposition, such as œ or ø, keeps
    its form.

    Parameters
    ----------
    title
        The title, such as "Hot dog" or "café".

    Returns
    -------
    str
        The title lowercased, without the combining marks of its canonical
        decomposition, and with "_" for each space: "hot_dog", "cafe".
    """
    decomposed = unicodedata.normalize("NFD", title.lower())
    kept_characters = []
    for character in decomposed:
        if not unicodedata.combining(character):
            kept_characters.append(character)
    # Composing again restores the letters that NFD split without a
    # combining mark, such as Hangul syllables.
    without_accents = unicodedata.normalize("NFC", "".join(kept_characters))
    return without_accents.replace(" ", "_")


def check_text(value: str, what: str) -> None:
    """Check a lemma, segment or surface against docs/graph_format.md §2.

    Parameters
    ----------
    value
        The text.
    what
        What the text is, for the error message, such as "lemma".

    Raises
    ------
    ValueError
        If the text is empty, begins or ends with whitespace, or holds a
        tab, a line break, a double quote or another control character.
    """
    if not value:
        message = f"empty {what}"
        raise ValueError(message)
    if value != value.strip():
        message = f"{what} begins or ends with whitespace: {value!r}"
        raise ValueError(message)
    if _FORBIDDEN_CHARACTER.search(value) is not None:
        message = f"{what} holds a forbidden character: {value!r}"
        raise ValueError(message)


def check_synset(synset: str) -> None:
    """Check that a synset is named like "02084071-n".

    Parameters
    ----------
    synset
        The synset's name.

    Raises
    ------
    ValueError
        If it is not eight digits, a hyphen and a part of speech.
    """
    if _SYNSET_FORM.fullmatch(synset) is None:
        message = f"not a synset name: {synset!r}"
        raise ValueError(message)


def _check_count(value: int, what: str) -> None:
    """Raise ValueError if a number that counts from 0 is below 0."""
    if value < 0:
        message = f"{what} below 0: {value}"
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Node:
    """A headword, with the senses that its graph's sense selection keeps."""

    lemma: str
    pos: Pos

    def __post_init__(self) -> None:
        """Check the lemma and the part of speech."""
        check_text(self.lemma, "lemma")
        parse_pos(self.pos)


@dataclass(frozen=True, slots=True)
class Edge:
    """An edge: `source` is used to define `target` (record-2: never a self-loop)."""

    source: Node
    target: Node

    def __post_init__(self) -> None:
        """Refuse an edge from a node to itself."""
        if self.source == self.target:
            message = f"an edge from a node to itself: {self.source} (record-2)"
            raise RecordError(message)


@dataclass(frozen=True, slots=True)
class Sense:
    """A (headword, synset) pair that the graph's sense selection keeps."""

    node: Node
    synset: str

    def __post_init__(self) -> None:
        """Check the synset and that it has the node's part of speech (record-1)."""
        check_synset(self.synset)
        if self.synset[-1] != self.node.pos:
            message = (
                f"synset {self.synset} has another part of speech than {self.node}"
                " (record-1)"
            )
            raise RecordError(message)


@dataclass(frozen=True, slots=True)
class Segment:
    """One segment of a synset's definition, under the dictionary's own number."""

    synset: str
    segment_index: int
    segment: str

    def __post_init__(self) -> None:
        """Check the synset's name, the number and the segment."""
        check_synset(self.synset)
        _check_count(self.segment_index, "segment_index")
        check_text(self.segment, "segment")


@dataclass(frozen=True, slots=True)
class Mention:
    """A span of a segment, from `start` to before `end`, standing for `node`."""

    synset: str
    segment_index: int
    start: int
    end: int
    surface: str
    node: Node

    def __post_init__(self) -> None:
        """Check the place of the span and its surface (record-3)."""
        check_synset(self.synset)
        _check_count(self.segment_index, "segment_index")
        if self.start < 0:
            message = f"a mention starts below 0: {self.start} (record-3)"
            raise RecordError(message)
        if self.end <= self.start:
            message = (
                f"a mention ends before it starts: {self.start}, {self.end} (record-3)"
            )
            raise RecordError(message)
        check_text(self.surface, "surface")
        if len(self.surface) != self.end - self.start:
            length = self.end - self.start
            message = f"surface {self.surface!r} is not {length} long (record-3)"
            raise RecordError(message)


def get_node_sort_key(node: Node) -> tuple[str, str]:
    """Return the key that orders the rows of nodes.tsv.

    Parameters
    ----------
    node
        A node.

    Returns
    -------
    tuple[str, str]
        Its part of speech and its lemma.
    """
    return (node.pos, node.lemma)


def get_edge_sort_key(edge: Edge) -> tuple[str, str, str, str]:
    """Return the key that orders the rows of edges.tsv.

    Parameters
    ----------
    edge
        An edge.

    Returns
    -------
    tuple[str, str, str, str]
        The part of speech and lemma of its source, then of its target.
    """
    return (edge.source.pos, edge.source.lemma, edge.target.pos, edge.target.lemma)


def get_sense_sort_key(sense: Sense) -> tuple[str, str, str]:
    """Return the key that orders the rows of senses.tsv.

    Parameters
    ----------
    sense
        A sense.

    Returns
    -------
    tuple[str, str, str]
        The part of speech and lemma of its node, then its synset.
    """
    return (sense.node.pos, sense.node.lemma, sense.synset)


def get_segment_sort_key(segment: Segment) -> tuple[str, int]:
    """Return the key that orders the rows of segments.tsv.

    Parameters
    ----------
    segment
        A segment.

    Returns
    -------
    tuple[str, int]
        Its synset and its number.
    """
    return (segment.synset, segment.segment_index)


def get_mention_sort_key(mention: Mention) -> tuple[str, int, int]:
    """Return the key that orders the rows of mentions.tsv.

    Parameters
    ----------
    mention
        A mention.

    Returns
    -------
    tuple[str, int, int]
        Its synset, its segment's number and its start.
    """
    return (mention.synset, mention.segment_index, mention.start)


@dataclass(frozen=True, slots=True)
class GraphId:
    """Which of the sixteen graphs (docs/graph_format.md §5)."""

    dictionary: Dictionary
    sense_selection: SenseSelection
    multi_token_matching: MultiTokenMatching

    def __post_init__(self) -> None:
        """Refuse a graph that docs/graph_format.md §5 does not list."""
        if self.dictionary not in DICTIONARIES:
            message = f"unknown dictionary: {self.dictionary!r}"
            raise ValueError(message)
        if self.sense_selection not in SENSE_SELECTIONS[self.dictionary]:
            message = (
                f"{self.dictionary} has no sense selection {self.sense_selection!r}"
            )
            raise ValueError(message)
        if self.multi_token_matching not in MULTI_TOKEN_MATCHINGS:
            message = f"unknown multi-token matching: {self.multi_token_matching!r}"
            raise ValueError(message)


def list_graph_ids(dictionaries: tuple[Dictionary, ...]) -> tuple[GraphId, ...]:
    """List the graphs of some dictionaries: by dictionary, selection, L0/L1.

    Parameters
    ----------
    dictionaries
        The dictionaries, in the order their graphs are listed.

    Returns
    -------
    tuple[GraphId, ...]
        For ("jwn", "pwn"): jwn/all/L0, jwn/all/L1, jwn/checked/L0, ...,
        pwn/shared/L1.
    """
    graph_ids: list[GraphId] = []
    for dictionary in dictionaries:
        for sense_selection in SENSE_SELECTIONS[dictionary]:
            for multi_token_matching in MULTI_TOKEN_MATCHINGS:
                graph_ids.append(
                    GraphId(dictionary, sense_selection, multi_token_matching)
                )
    return tuple(graph_ids)


# The ten graphs that scripts/graphs/02_build_graph.py builds from the two WordNets.
WORDNET_GRAPH_IDS = list_graph_ids(WORDNETS)
# The six graphs that the Wiktionary preprocessing builds.
WIKTIONARY_GRAPH_IDS = list_graph_ids(("wkt",))
ALL_GRAPH_IDS = WORDNET_GRAPH_IDS + WIKTIONARY_GRAPH_IDS


def format_graph_path(graph_id: GraphId) -> str:
    """Return a graph's path, such as "jwn/all/L1".

    Parameters
    ----------
    graph_id
        The graph.

    Returns
    -------
    str
        Its dictionary, sense selection and multi-token matching, joined
        by "/": the folder under data/processed and the name used in
        command-line options and reports.
    """
    return "/".join(
        [graph_id.dictionary, graph_id.sense_selection, graph_id.multi_token_matching]
    )


def parse_graph_path(path: str) -> GraphId:
    """Read a graph's path, such as "jwn/all/L1".

    Parameters
    ----------
    path
        The path, as format_graph_path() writes it.

    Returns
    -------
    GraphId
        The graph it names.

    Raises
    ------
    ValueError
        If the path does not name one of the sixteen graphs.
    """
    for graph_id in ALL_GRAPH_IDS:
        if format_graph_path(graph_id) == path:
            return graph_id
    message = f"not one of the graphs of docs/graph_format.md: {path!r}"
    raise ValueError(message)


def get_graph_dir(processed_dir: Path, graph_id: GraphId) -> Path:
    """Return a graph's folder.

    Parameters
    ----------
    processed_dir
        The folder that holds every graph, such as data/processed.
    graph_id
        The graph.

    Returns
    -------
    Path
        processed_dir/<dictionary>/<sense selection>/<L0 or L1>.
    """
    return (
        processed_dir
        / graph_id.dictionary
        / graph_id.sense_selection
        / graph_id.multi_token_matching
    )


def get_results_dir(results_dir: Path, stage: str, graph_id: GraphId) -> Path:
    """Return the folder of one later stage's results for one graph.

    Parameters
    ----------
    results_dir
        The folder that holds the results of every stage, such as
        data/results.
    stage
        The name of the stage, such as "kernel_and_core".
    graph_id
        The graph the results were computed from.

    Returns
    -------
    Path
        results_dir/<stage>/<dictionary>/<sense selection>/<L0 or L1>
        (docs/graph_format.md §3).
    """
    return get_graph_dir(results_dir / stage, graph_id)


def _check_nodes_in_order(nodes: tuple[Node, ...]) -> None:
    """Raise ValueError unless every node comes strictly after the one before."""
    for position in range(1, len(nodes)):
        previous_key = get_node_sort_key(nodes[position - 1])
        if not previous_key < get_node_sort_key(nodes[position]):
            message = f"nodes out of order or repeated at {nodes[position]}"
            raise ValueError(message)


def _check_edges_in_order(edges: tuple[Edge, ...]) -> None:
    """Raise ValueError unless every edge comes strictly after the one before."""
    for position in range(1, len(edges)):
        previous_key = get_edge_sort_key(edges[position - 1])
        if not previous_key < get_edge_sort_key(edges[position]):
            message = f"edges out of order or repeated at {edges[position]}"
            raise ValueError(message)


def _check_senses_in_order(senses: tuple[Sense, ...]) -> None:
    """Raise ValueError unless every sense comes strictly after the one before."""
    for position in range(1, len(senses)):
        previous_key = get_sense_sort_key(senses[position - 1])
        if not previous_key < get_sense_sort_key(senses[position]):
            message = f"senses out of order or repeated at {senses[position]}"
            raise ValueError(message)


def _check_segments_in_order(segments: tuple[Segment, ...]) -> None:
    """Raise ValueError unless every segment comes strictly after the one before."""
    for position in range(1, len(segments)):
        previous_key = get_segment_sort_key(segments[position - 1])
        if not previous_key < get_segment_sort_key(segments[position]):
            message = f"segments out of order or repeated at {segments[position]}"
            raise ValueError(message)


def _check_mentions_in_order(mentions: tuple[Mention, ...]) -> None:
    """Raise ValueError unless every mention comes strictly after the one before."""
    for position in range(1, len(mentions)):
        previous_key = get_mention_sort_key(mentions[position - 1])
        if not previous_key < get_mention_sort_key(mentions[position]):
            message = f"mentions out of order or repeated at {mentions[position]}"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class DefinitionGraph:
    """A graph's nodes and edges, each in the order of its file.

    A node's number is its position in `nodes`; rules.index_graph turns
    the edges into lists of neighbors by number.
    """

    graph_id: GraphId
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        """Check the order, that the graph is not empty, and record-4."""
        _check_nodes_in_order(self.nodes)
        _check_edges_in_order(self.edges)
        if not self.nodes or not self.edges:
            message = f"{format_graph_path(self.graph_id)}: no node or no edge"
            raise ValueError(message)
        node_set = set(self.nodes)
        for edge in self.edges:
            if edge.source not in node_set or edge.target not in node_set:
                graph = format_graph_path(self.graph_id)
                message = f"{graph}: {edge} joins a missing node (record-4)"
                raise RecordError(message)


@dataclass(frozen=True, slots=True)
class GraphParts:
    """All five files of a graph, each in the order of its file."""

    graph: DefinitionGraph
    senses: tuple[Sense, ...]
    segments: tuple[Segment, ...]
    mentions: tuple[Mention, ...]

    def __post_init__(self) -> None:
        """Check the order of the records and that no file is empty."""
        _check_senses_in_order(self.senses)
        _check_segments_in_order(self.segments)
        _check_mentions_in_order(self.mentions)
        if not self.senses or not self.segments or not self.mentions:
            message = f"{format_graph_path(self.graph.graph_id)}: a file without rows"
            raise ValueError(message)


@dataclass(frozen=True, slots=True)
class IndexedGraph:
    """A graph with its nodes numbered, for algorithms that walk the edges.

    Node number i is nodes[i]. out_neighbors[i] holds the numbers of the
    nodes that node i is used to define (the targets of its edges), and
    in_neighbors[i] the numbers of the nodes used to define node i (the
    sources of the edges into it). Both lists are sorted by number.
    """

    graph_id: GraphId
    nodes: tuple[Node, ...]
    out_neighbors: tuple[tuple[int, ...], ...]
    in_neighbors: tuple[tuple[int, ...], ...]
