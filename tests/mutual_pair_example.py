"""Three small graphs whose mutual pairs can be followed by hand.

Every node is a noun. A definition is a text of space-separated pieces;
a piece that is the lemma of a node of the same graph, without a final
period, is a mention of that node, so the edges are those the mentions
make (find_edges). Synset k is named 0000000k-n.

JWN (jwn/all/L1): ja has synsets 1 and 5, jb 2, jc 3, jd 4, je 7, jf 8,
jg 10, jh 11, ji 12. Definitions: 1 "jb", 5 "jc", 2 "ja", 3 "jd", 4 "jc",
7 "jf", 8 "je", 10 "ji", 11 "jg", 12 "jh". Edges: jb -> ja, jc -> ja,
ja -> jb, jd -> jc, jc -> jd, jf -> je, je -> jf, and the cycle
jg -> jh -> ji -> jg. Mutual pairs (ja, jb), (jc, jd), (je, jf), each a
component of two nodes; the Core jg, jh, ji holds none, and no English
node shares its synsets.

PWN (pwn/shared/L1): a has synset 1, b 2, c 3, d and h 4, e 5, g 7 and 8.
Definitions: 1 "the b.", 2 "e", 5 "b", 3 "d", 4 "c", 7 and 8 "plain".
Edges: b -> a, e -> b, b -> e, d -> c, c -> d, c -> h. Mutual pairs
(b, e), (c, d).

Wiktionary (wkt/pwn_shared/L1): a has synset 101, b 102, c 103, d 104,
e 105 (g and h are no Wiktionary nodes). Definitions: 101 "b or c",
102 "a", 103 "a", 104 "e", 105 "Synonym of nothing". Edges: b -> a,
c -> a, a -> b, a -> c, e -> d. Mutual pairs (a, b), (a, c).
"""

from defgraph.graph.graph_io import write_graph_files, write_manifest
from defgraph.graph.rules import find_edges
from defgraph.graph.types import (
    DefinitionGraph,
    GraphId,
    GraphParts,
    Mention,
    Node,
    Segment,
    Sense,
    get_node_sort_key,
    get_sense_sort_key,
)

JWN_ID = GraphId("jwn", "all", "L1")
PWN_ID = GraphId("pwn", "shared", "L1")
WIKTIONARY_ID = GraphId("wkt", "pwn_shared", "L1")
JWN_SYNSETS = {
    "ja": [1, 5],
    "jb": [2],
    "jc": [3],
    "jd": [4],
    "je": [7],
    "jf": [8],
    "jg": [10],
    "jh": [11],
    "ji": [12],
}
JWN_DEFINITIONS = {
    1: "jb",
    5: "jc",
    2: "ja",
    3: "jd",
    4: "jc",
    7: "jf",
    8: "je",
    10: "ji",
    11: "jg",
    12: "jh",
}
PWN_SYNSETS = {"a": [1], "b": [2], "c": [3], "d": [4], "e": [5], "g": [7, 8], "h": [4]}
PWN_DEFINITIONS = {
    1: "the b.",
    2: "e",
    5: "b",
    3: "d",
    4: "c",
    7: "plain",
    8: "plain",
}
WIKTIONARY_SYNSETS = {"a": [101], "b": [102], "c": [103], "d": [104], "e": [105]}
WIKTIONARY_DEFINITIONS = {
    101: "b or c",
    102: "a",
    103: "a",
    104: "e",
    105: "Synonym of nothing",
}


def node(lemma):
    """Return the noun with this lemma."""
    return Node(lemma, "n")


def make_synset(number):
    """Return a noun synset's name, such as 00000004-n."""
    return f"{number:08d}-n"


def find_mentions(synset, text, nodes_by_lemma):
    """Find the mentions in one segment: the pieces that are node lemmas."""
    mentions = []
    start = 0
    for piece in text.split(" "):
        lemma = piece.rstrip(".")
        if lemma in nodes_by_lemma:
            mentions.append(
                Mention(
                    synset, 0, start, start + len(lemma), lemma, nodes_by_lemma[lemma]
                )
            )
        start += len(piece) + 1
    return mentions


def make_parts(graph_id, synsets_by_lemma, definitions):
    """Make all five files of a graph whose edges follow its mentions."""
    nodes_by_lemma = {}
    senses = []
    for lemma, numbers in synsets_by_lemma.items():
        nodes_by_lemma[lemma] = node(lemma)
        for number in numbers:
            senses.append(Sense(node(lemma), make_synset(number)))
    senses.sort(key=get_sense_sort_key)
    segments = []
    mentions = []
    for number in sorted(definitions):
        synset = make_synset(number)
        segments.append(Segment(synset, 0, definitions[number]))
        mentions += find_mentions(synset, definitions[number], nodes_by_lemma)
    nodes = sorted(nodes_by_lemma.values(), key=get_node_sort_key)
    edges = find_edges(senses, mentions)
    graph = DefinitionGraph(graph_id, tuple(nodes), edges)
    return GraphParts(graph, tuple(senses), tuple(segments), tuple(mentions))


def make_jwn():
    """Return the files of the JWN graph."""
    return make_parts(JWN_ID, JWN_SYNSETS, JWN_DEFINITIONS)


def make_pwn():
    """Return the files of the PWN graph."""
    return make_parts(PWN_ID, PWN_SYNSETS, PWN_DEFINITIONS)


def make_wiktionary():
    """Return the files of the Wiktionary graph."""
    return make_parts(WIKTIONARY_ID, WIKTIONARY_SYNSETS, WIKTIONARY_DEFINITIONS)


def write_example(processed_dir):
    """Write the three graphs."""
    for parts in (make_jwn(), make_pwn(), make_wiktionary()):
        write_graph_files(processed_dir, parts)
        write_manifest(processed_dir, parts.graph.graph_id, None)
