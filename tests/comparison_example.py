"""A two-language example small enough to work out by hand.

Source (pwn/shared/L1): a -> b -> c -> a is the Core, d and e define each
other (a mutual pair), and f defines a but lies on no cycle.
Target (jwn/all/L1): x -> y -> z -> x is the Core, u and v define each
other, and w defines x but lies on no cycle. Every node is a noun.

Synsets give the translations from the source:
a -> x, b -> y, c -> u, d -> y, e -> w, f -> none.
"""

import numpy as np

from defgraph.comparison.directions import CoreSnapshots, make_language
from defgraph.graph.graph_io import write_graph_files, write_manifest
from defgraph.graph.types import (
    DefinitionGraph,
    Edge,
    GraphId,
    GraphParts,
    Mention,
    Node,
    Segment,
    Sense,
    get_edge_sort_key,
    get_node_sort_key,
    get_sense_sort_key,
)

SOURCE_ID = GraphId("pwn", "shared", "L1")
TARGET_ID = GraphId("jwn", "all", "L1")
SOURCE_EDGES = [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "d"), ("f", "a")]
TARGET_EDGES = [("x", "y"), ("y", "z"), ("z", "x"), ("u", "v"), ("v", "u"), ("w", "x")]
SOURCE_SYNSETS = {"a": [1], "b": [2], "c": [3], "d": [4], "e": [5], "f": [6]}
# Source Core a, b, c: snapshots {a}, {a}, {b}, {c} in two batches of two:
# batch shares (1, 0, 0) and (0, 0.5, 0.5); shares a 0.5, b 0.25, c 0.25.
SOURCE_ROWS = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
# Target Core x, y, z: snapshots {x}, {y}, {z}, {x}.
TARGET_ROWS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
TARGET_SYNSETS = {"x": [1], "y": [2, 4], "z": [9], "u": [3], "v": [8], "w": [5]}


def make_synset(number):
    """Return a noun synset's name, such as 00000004-n."""
    return f"{number:08d}-n"


def make_graph(graph_id, edge_pairs):
    """Make a graph of nouns from (source, target) lemma pairs."""
    lemmas = set()
    for source, target in edge_pairs:
        lemmas.update([source, target])
    nodes = sorted((Node(lemma, "n") for lemma in lemmas), key=get_node_sort_key)
    edges = []
    for source, target in edge_pairs:
        edges.append(Edge(Node(source, "n"), Node(target, "n")))
    return DefinitionGraph(
        graph_id, tuple(nodes), tuple(sorted(edges, key=get_edge_sort_key))
    )


def make_senses(synsets_by_lemma):
    """Make the senses of the example, in the order of senses.tsv."""
    senses = []
    for lemma, numbers in synsets_by_lemma.items():
        for number in numbers:
            senses.append(Sense(Node(lemma, "n"), make_synset(number)))
    return tuple(sorted(senses, key=get_sense_sort_key))


def make_source():
    """Return the source graph and its senses."""
    return make_graph(SOURCE_ID, SOURCE_EDGES), make_senses(SOURCE_SYNSETS)


def make_target():
    """Return the target graph and its senses."""
    return make_graph(TARGET_ID, TARGET_EDGES), make_senses(TARGET_SYNSETS)


# A Wiktionary copy of the source (wkt/pwn_shared/L1): the same nodes and
# edges, but each node has a synset of its own, numbered from 101 as the
# Wiktionary preprocessing numbers senses, so no synset is shared with JWN.
WIKTIONARY_ID = GraphId("wkt", "pwn_shared", "L1")
WIKTIONARY_SYNSETS = {
    "a": [101],
    "b": [102],
    "c": [103],
    "d": [104],
    "e": [105],
    "f": [106],
}


def make_wiktionary_source():
    """Return the Wiktionary copy of the source graph and its senses."""
    return make_graph(WIKTIONARY_ID, SOURCE_EDGES), make_senses(WIKTIONARY_SYNSETS)


def write_example_graph(processed_dir, graph, senses):
    """Write one graph of the example as graph files with a manifest.

    Each synset gets one segment, and each edge one mention of its source
    in a segment of its target's first synset, so that the files are
    complete; the comparison reads only nodes, edges and senses.
    """
    synset_by_lemma = {}
    for sense in senses:
        synset_by_lemma.setdefault(sense.node.lemma, sense.synset)
    segments = []
    for synset in sorted({sense.synset for sense in senses}):
        segments.append(Segment(synset, 0, "defined by a word"))
    mentions = []
    for edge in graph.edges:
        synset = synset_by_lemma[edge.target.lemma]
        lemma = edge.source.lemma
        mentions.append(Mention(synset, 0, 0, len(lemma), lemma, edge.source))
    mentions.sort(
        key=lambda mention: (mention.synset, mention.segment_index, mention.start)
    )
    parts = GraphParts(graph, senses, tuple(segments), tuple(_drop_repeated(mentions)))
    write_graph_files(processed_dir, parts)
    write_manifest(processed_dir, graph.graph_id, None)


def _drop_repeated(mentions):
    """Keep one mention per (synset, segment, start), as mentions.tsv must."""
    kept = []
    seen = set()
    for mention in mentions:
        key = (mention.synset, mention.segment_index, mention.start)
        if key not in seen:
            seen.add(key)
            kept.append(mention)
    return kept


def make_snapshots(rows):
    """One run of the given rows, cut into two batches."""
    packed = np.packbits(np.array(rows, dtype=np.uint8), axis=1)
    return CoreSnapshots(packed_runs=[packed], batches_per_run=2, is_pooled=False)


def make_example_languages():
    """Return the source and target languages at size penalty 8."""
    source_graph, source_senses = make_source()
    target_graph, target_senses = make_target()
    source = make_language(source_graph, source_senses, 8, make_snapshots(SOURCE_ROWS))
    target = make_language(target_graph, target_senses, 8, make_snapshots(TARGET_ROWS))
    return source, target


# An English variant (two PWN graphs): the source is the same pwn/shared
# graph; the target, pwn/all, has the Core a -> b -> c -> a, the mutual
# pair d and g, and e defining a without lying on a cycle. g has synset 1,
# as source a has: a synset match would pair a with g, the same headword
# never does.
ENGLISH_TARGET_ID = GraphId("pwn", "all", "L1")
ENGLISH_TARGET_EDGES = [
    ("a", "b"),
    ("b", "c"),
    ("c", "a"),
    ("d", "g"),
    ("g", "d"),
    ("e", "a"),
]
ENGLISH_TARGET_SYNSETS = {
    "a": [11],
    "b": [12],
    "c": [13],
    "d": [14],
    "e": [15],
    "g": [1],
}


def make_english_example_languages():
    """Return pwn/shared and pwn/all of the English variant, at size penalty 8."""
    source_graph, source_senses = make_source()
    target_graph = make_graph(ENGLISH_TARGET_ID, ENGLISH_TARGET_EDGES)
    target_senses = make_senses(ENGLISH_TARGET_SYNSETS)
    source = make_language(source_graph, source_senses, 8, make_snapshots(SOURCE_ROWS))
    target = make_language(target_graph, target_senses, 8, make_snapshots(TARGET_ROWS))
    return source, target
