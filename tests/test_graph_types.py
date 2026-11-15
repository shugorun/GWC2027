"""Tests for src/defgraph/graph/types.py: every record checks its own values.

Each rule of docs/graph_format.md that a record checks is tried on both
sides: a value it must accept and a close one it must refuse. The expected
orders and paths are written out by hand from the rules in that file.
"""

from pathlib import Path

import pytest

from defgraph.graph.types import (
    ALL_GRAPH_IDS,
    DefinitionGraph,
    Edge,
    GraphId,
    GraphParts,
    Mention,
    Node,
    RecordError,
    Segment,
    Sense,
    check_synset,
    check_text,
    format_graph_path,
    get_edge_sort_key,
    get_graph_dir,
    get_mention_sort_key,
    get_node_sort_key,
    get_results_dir,
    get_segment_sort_key,
    get_sense_sort_key,
    make_pwn_style_lemma,
    parse_graph_path,
    parse_pos,
    parse_wordnet,
)

DOG = Node("dog", "n")
ANIMAL = Node("animal", "n")
BARK = Node("bark", "v")
JWN_ALL_L0 = GraphId("jwn", "all", "L0")


def test_parse_pos_reads_the_four_parts_of_speech_and_nothing_else():
    assert [parse_pos(value) for value in ["n", "v", "a", "r"]] == ["n", "v", "a", "r"]
    for value in ["s", "N", "", "n "]:
        with pytest.raises(ValueError, match="unknown part of speech"):
            parse_pos(value)


@pytest.mark.parametrize(
    ("title", "lemma"),
    [
        # By hand from docs/graph_format.md §2: lowercase, accents off, "_".
        ("Hot dog", "hot_dog"),
        ("café", "cafe"),
        ("Naïveté", "naivete"),
        ("US", "us"),
        ("Ångström", "angstrom"),
        # Already spelled like PWN, so left as it is.
        ("hot_dog", "hot_dog"),
        ("o'clock", "o'clock"),
        ("st._bernard", "st._bernard"),
        # No canonical decomposition, so no accent to remove.
        ("œuvre", "œuvre"),
        ("π", "π"),
    ],
)
def test_a_wiktionary_title_is_spelled_like_a_pwn_lemma(title, lemma):
    assert make_pwn_style_lemma(title) == lemma
    # Spelling twice changes nothing, which graph-7 relies on.
    assert make_pwn_style_lemma(lemma) == lemma


def test_parse_wordnet_reads_jwn_and_pwn_but_not_wiktionary():
    assert [parse_wordnet(value) for value in ["jwn", "pwn"]] == ["jwn", "pwn"]
    for value in ["wkt", "PWN", ""]:
        with pytest.raises(ValueError, match="not a WordNet"):
            parse_wordnet(value)


@pytest.mark.parametrize(
    "value",
    [
        "dog",
        "hot dog",
        "o'clock",
        "st._bernard",
        "十分に",
        "𠮟る",
        "\N{FULLWIDTH LATIN CAPITAL LETTER C}\N{FULLWIDTH LATIN CAPITAL LETTER D}",
    ],
)
def test_check_text_accepts_plain_text(value):
    check_text(value, "lemma")


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("", "empty"),
        (" dog", "whitespace"),
        ("dog ", "whitespace"),
        ("dog\N{IDEOGRAPHIC SPACE}", "whitespace"),
        ("a\tb", "forbidden"),
        ("a\nb", "forbidden"),
        ("a\rb", "forbidden"),
        ('say "hi"', "forbidden"),
        ("a\x00b", "forbidden"),
        ("a\x85b", "forbidden"),
        ("a\N{LINE SEPARATOR}b", "forbidden"),
        ("a\N{PARAGRAPH SEPARATOR}b", "forbidden"),
    ],
)
def test_check_text_refuses_what_the_format_forbids(value, reason):
    with pytest.raises(ValueError, match=reason):
        check_text(value, "lemma")


def test_check_synset_wants_eight_digits_a_hyphen_and_a_part_of_speech():
    for synset in ["02084071-n", "00000010-a", "99999999-r"]:
        check_synset(synset)
    for synset in [
        "2084071-n",
        "020840711-n",
        "02084071-s",
        "02084071n",
        "02084071-n ",
    ]:
        with pytest.raises(ValueError, match="not a synset name"):
            check_synset(synset)


def test_a_node_checks_its_lemma_and_part_of_speech():
    assert Node("hot_dog", "n").lemma == "hot_dog"
    with pytest.raises(ValueError, match="unknown part of speech"):
        Node("dog", "s")
    with pytest.raises(ValueError, match="empty lemma"):
        Node("", "n")


def test_an_edge_never_runs_from_a_node_to_itself():
    assert Edge(ANIMAL, DOG).target == DOG
    # The same lemma with another part of speech is another node.
    assert Edge(Node("bark", "n"), BARK).source == Node("bark", "n")
    with pytest.raises(RecordError, match=r"from a node to itself.*\(record-2\)"):
        Edge(DOG, Node("dog", "n"))


def test_a_sense_has_the_part_of_speech_of_its_synset():
    assert Sense(DOG, "02084071-n").synset == "02084071-n"
    with pytest.raises(RecordError, match=r"another part of speech.*\(record-1\)"):
        Sense(DOG, "02084071-v")
    with pytest.raises(ValueError, match="not a synset name"):
        Sense(DOG, "dog-n")


def test_a_segment_has_a_number_from_zero_and_real_text():
    assert Segment("02084071-n", 0, "an animal that can bark").segment_index == 0
    assert Segment("02084071-n", 2, "not a hot dog").segment_index == 2
    with pytest.raises(ValueError, match="below 0"):
        Segment("02084071-n", -1, "an animal")
    with pytest.raises(ValueError, match="whitespace"):
        Segment("02084071-n", 0, "an animal ")


def test_a_mention_has_a_span_as_long_as_its_surface():
    # "an animal that can bark": "animal" is characters 3 to 8, so end is 9.
    mention = Mention("02084071-n", 0, 3, 9, "animal", ANIMAL)
    assert mention.end - mention.start == len("animal")
    with pytest.raises(RecordError, match=r"starts below 0: -1 \(record-3\)"):
        Mention("02084071-n", 0, -1, 5, "animal", ANIMAL)
    with pytest.raises(RecordError, match=r"ends before it starts.*\(record-3\)"):
        Mention("02084071-n", 0, 3, 3, "animal", ANIMAL)
    with pytest.raises(RecordError, match=r"is not 5 long \(record-3\)"):
        Mention("02084071-n", 0, 3, 8, "animal", ANIMAL)
    with pytest.raises(ValueError, match="whitespace"):
        Mention("02084071-n", 0, 2, 9, " animal", ANIMAL)


def test_a_non_bmp_character_counts_as_one_position():
    # "𠮟られた犬": 𠮟 is position 0 and 犬 position 4, as Python counts.
    segment = "𠮟られた犬"
    assert segment[4:5] == "犬"
    assert Mention("00000060-v", 0, 4, 5, "犬", Node("犬", "n")).end == 5


def test_the_sort_keys_put_the_part_of_speech_before_the_lemma():
    # By hand: "a" (adjective) comes before "n", whatever the lemmas are.
    hot = Node("hot", "a")
    nodes = [DOG, hot, ANIMAL]
    assert sorted(nodes, key=get_node_sort_key) == [hot, ANIMAL, DOG]
    edges = [Edge(DOG, BARK), Edge(ANIMAL, DOG), Edge(hot, DOG)]
    assert sorted(edges, key=get_edge_sort_key) == [
        Edge(hot, DOG),
        Edge(ANIMAL, DOG),
        Edge(DOG, BARK),
    ]
    senses = [Sense(DOG, "00000050-n"), Sense(DOG, "00000040-n")]
    assert sorted(senses, key=get_sense_sort_key)[0].synset == "00000040-n"


def test_numbers_sort_as_numbers_not_as_text():
    # As text "10" < "9"; as numbers 9 < 10.
    nine = Segment("00000010-n", 9, "nine")
    ten = Segment("00000010-n", 10, "ten")
    assert sorted([ten, nine], key=get_segment_sort_key) == [nine, ten]
    early = Mention("00000010-n", 0, 9, 10, "x", DOG)
    late = Mention("00000010-n", 0, 10, 11, "y", DOG)
    assert sorted([late, early], key=get_mention_sort_key) == [early, late]


def test_the_sixteen_graphs_in_their_fixed_order():
    assert [format_graph_path(graph_id) for graph_id in ALL_GRAPH_IDS] == [
        "jwn/all/L0",
        "jwn/all/L1",
        "jwn/checked/L0",
        "jwn/checked/L1",
        "pwn/all/L0",
        "pwn/all/L1",
        "pwn/first/L0",
        "pwn/first/L1",
        "pwn/shared/L0",
        "pwn/shared/L1",
        "wkt/all/L0",
        "wkt/all/L1",
        "wkt/pwn_all/L0",
        "wkt/pwn_all/L1",
        "wkt/pwn_shared/L0",
        "wkt/pwn_shared/L1",
    ]


@pytest.mark.parametrize(
    ("dictionary", "sense_selection", "multi_token_matching", "reason"),
    [
        ("jwn", "first", "L0", "no sense selection"),
        ("jwn", "shared", "L0", "no sense selection"),
        ("pwn", "checked", "L1", "no sense selection"),
        ("pwn", "pwn_all", "L1", "no sense selection"),
        ("wkt", "first", "L0", "no sense selection"),
        ("wkt", "shared", "L1", "no sense selection"),
        ("wn", "all", "L0", "unknown dictionary"),
        ("pwn", "all", "L2", "unknown multi-token matching"),
    ],
)
def test_a_graph_id_refuses_a_graph_that_is_not_one_of_the_sixteen(
    dictionary, sense_selection, multi_token_matching, reason
):
    with pytest.raises(ValueError, match=reason):
        GraphId(dictionary, sense_selection, multi_token_matching)


def test_a_formatted_graph_path_reads_back_and_names_the_folder():
    graph_id = parse_graph_path("pwn/shared/L1")
    assert graph_id == GraphId("pwn", "shared", "L1")
    assert format_graph_path(graph_id) == "pwn/shared/L1"
    assert get_graph_dir(Path("data/processed"), graph_id) == Path(
        "data/processed/pwn/shared/L1"
    )
    wiktionary_id = parse_graph_path("wkt/pwn_shared/L1")
    assert wiktionary_id == GraphId("wkt", "pwn_shared", "L1")
    for path in ["jwn/first/L0", "jwn/all", "jwn/all/L1/", "JWN/all/L1"]:
        with pytest.raises(ValueError, match="not one of the graphs"):
            parse_graph_path(path)


def test_the_results_of_a_stage_go_under_its_name_then_the_graph_path():
    # docs/graph_format.md §3: data/results/<stage>/<graph>/.
    graph_id = parse_graph_path("jwn/checked/L0")
    assert get_results_dir(Path("data/results"), "kernel_and_core", graph_id) == Path(
        "data/results/kernel_and_core/jwn/checked/L0"
    )


def test_a_definition_graph_holds_its_nodes_and_edges_in_file_order():
    # In file order: nodes by (pos, lemma), edges by source then target.
    graph = DefinitionGraph(JWN_ALL_L0, (ANIMAL, DOG, BARK), (Edge(ANIMAL, DOG),))
    assert graph.nodes == (ANIMAL, DOG, BARK)


@pytest.mark.parametrize(
    ("nodes", "edges", "reason"),
    [
        ((DOG, ANIMAL), (Edge(ANIMAL, DOG),), "nodes out of order"),
        ((ANIMAL, ANIMAL, DOG), (Edge(ANIMAL, DOG),), "nodes out of order or repeated"),
        (
            (ANIMAL, DOG, BARK),
            (Edge(DOG, BARK), Edge(ANIMAL, DOG)),
            "edges out of order",
        ),
        ((ANIMAL, DOG), (Edge(ANIMAL, DOG), Edge(ANIMAL, DOG)), "repeated"),
        ((ANIMAL, DOG), (), "no node or no edge"),
        ((), (), "no node or no edge"),
        ((ANIMAL, DOG), (Edge(DOG, BARK),), r"joins a missing node \(record-4\)"),
        ((ANIMAL, DOG), (Edge(BARK, DOG),), r"joins a missing node \(record-4\)"),
    ],
)
def test_a_definition_graph_refuses_what_its_files_could_not_hold(nodes, edges, reason):
    with pytest.raises(ValueError, match=reason):
        DefinitionGraph(JWN_ALL_L0, nodes, edges)


def make_parts(senses, segments, mentions):
    graph = DefinitionGraph(JWN_ALL_L0, (ANIMAL, DOG), (Edge(ANIMAL, DOG),))
    return GraphParts(graph, senses, segments, mentions)


ANIMAL_SENSE = Sense(ANIMAL, "00000020-n")
DOG_SENSE = Sense(DOG, "00000040-n")
DOG_SEGMENT = Segment("00000040-n", 0, "an animal")
ANIMAL_SEGMENT = Segment("00000020-n", 0, "a thing")
ANIMAL_MENTION = Mention("00000040-n", 0, 3, 9, "animal", ANIMAL)


def test_graph_parts_hold_every_file_in_file_order():
    parts = make_parts(
        (ANIMAL_SENSE, DOG_SENSE), (ANIMAL_SEGMENT, DOG_SEGMENT), (ANIMAL_MENTION,)
    )
    assert parts.senses == (ANIMAL_SENSE, DOG_SENSE)


@pytest.mark.parametrize(
    ("senses", "segments", "mentions", "reason"),
    [
        (
            (DOG_SENSE, ANIMAL_SENSE),
            (ANIMAL_SEGMENT, DOG_SEGMENT),
            (ANIMAL_MENTION,),
            "senses out of order",
        ),
        (
            (ANIMAL_SENSE, ANIMAL_SENSE),
            (ANIMAL_SEGMENT, DOG_SEGMENT),
            (ANIMAL_MENTION,),
            "senses out of order or repeated",
        ),
        (
            (ANIMAL_SENSE, DOG_SENSE),
            (DOG_SEGMENT, ANIMAL_SEGMENT),
            (ANIMAL_MENTION,),
            "segments out of order",
        ),
        (
            (ANIMAL_SENSE, DOG_SENSE),
            (ANIMAL_SEGMENT, ANIMAL_SEGMENT),
            (ANIMAL_MENTION,),
            "segments out of order or repeated",
        ),
        (
            (ANIMAL_SENSE, DOG_SENSE),
            (ANIMAL_SEGMENT, DOG_SEGMENT),
            (ANIMAL_MENTION, ANIMAL_MENTION),
            "mentions out of order or repeated",
        ),
        ((ANIMAL_SENSE, DOG_SENSE), (ANIMAL_SEGMENT, DOG_SEGMENT), (), "without rows"),
    ],
)
def test_graph_parts_refuse_files_out_of_order_or_empty(
    senses, segments, mentions, reason
):
    with pytest.raises(ValueError, match=reason):
        make_parts(senses, segments, mentions)
