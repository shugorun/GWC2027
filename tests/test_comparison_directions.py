"""Tests for src/defgraph/comparison/directions.py on comparison_example.py.

Every expected value is worked out by hand in the comments, from the
example's graphs and from snapshots written by hand.
"""

import random
from dataclasses import replace
from fractions import Fraction

import pytest

from comparison_example import (
    SOURCE_EDGES,
    SOURCE_ID,
    SOURCE_ROWS,
    SOURCE_SYNSETS,
    TARGET_EDGES,
    TARGET_ID,
    TARGET_ROWS,
    TARGET_SYNSETS,
    WIKTIONARY_ID,
    WIKTIONARY_SYNSETS,
    make_english_example_languages,
    make_example_languages,
    make_senses,
    make_snapshots,
)
from defgraph.comparison.directions import (
    CELL_RULE_ANALYSES,
    COMPARISON_GRAPHS,
    DIRECTION_NAMES,
    MAIN_COMPARISON,
    PWN_HEADWORD_TRANSLATION,
    PWN_SENSE_GRAPHS,
    SAME_HEADWORD_TRANSLATION,
    SENSE_RANGE,
    SENSE_RANGE_SYNSETS,
    SYNSET_TRANSLATION,
    TRANSLATION_KINDS,
    WIKTIONARY_JWN,
    WIKTIONARY_SHARED,
    WIKTIONARY_SHARED_SYNSETS,
    RunCounts,
    count_degrees,
    describe_cells,
    find_coverage_share,
    find_direction_graphs,
    list_analyses,
    make_direction,
    make_held_values,
    make_language,
    prepare_analysis,
    run_analysis,
    select_positions,
)
from defgraph.comparison.translations import lend_pwn_senses
from defgraph.graph.types import (
    DefinitionGraph,
    Edge,
    GraphId,
    Node,
    Sense,
    get_edge_sort_key,
    get_node_sort_key,
    get_sense_sort_key,
)


def make_example_direction():
    """Return the direction from the example's source to its target."""
    source, target = make_example_languages()
    return make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)


def nodes(*lemmas):
    """Return nouns with the given lemmas."""
    return tuple(Node(lemma, "n") for lemma in lemmas)


def test_languages_by_hand():
    # Cycle nodes: the triangle and the pair; f lies on no cycle. The Core
    # is numbered in the order of nodes.tsv; d and e have exact share 1/2.
    direction = make_example_direction()
    source = direction.source
    assert source.cycle_nodes == nodes("a", "b", "c", "d", "e")
    assert source.core_numbers == dict(
        zip(nodes("a", "b", "c"), [0, 1, 2], strict=True)
    )
    assert source.exact_shares == {
        Node("d", "n"): Fraction(1, 2),
        Node("e", "n"): Fraction(1, 2),
    }
    assert len(source.core_units) == 1
    assert source.core_units[0].tolist() == [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]


def test_direction_by_hand():
    # Translations a -> x, b -> y, c -> u, d -> y, e -> w (comparison_example).
    # Target Core x, y, z = 0, 1, 2. None of x in batches: {x},{y} -> 0.5;
    # {z},{x} -> 0.5. None of y: 0.5 and 1. c and e have no translation in
    # the Core: 1. Exact part: u is half of the pair u, v -> 1/2 for c.
    direction = make_example_direction()
    assert direction.translations == (
        nodes("x"),
        nodes("y"),
        nodes("u"),
        nodes("y"),
        nodes("w"),
    )
    assert direction.core_none_units[0].tolist() == [
        [0.5, 0.5, 1.0, 0.5, 1.0],
        [0.5, 1.0, 1.0, 1.0, 1.0],
    ]
    assert direction.exact_none.tolist() == [1.0, 1.0, 0.5, 1.0, 1.0]


def test_analysis_nodes_by_hand():
    direction = make_example_direction()
    # Every cycle node has a translation (e's, w, lies on no cycle).
    assert select_positions(direction, "main_cells") == (
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
    )
    # Core only: a, b, c; c's translation u is not in the target Core.
    assert select_positions(direction, "core_only") == ([0, 1, 2], [0, 1])
    with pytest.raises(ValueError, match="unknown analysis"):
        select_positions(direction, "all_nodes")
    # Degrees in the source graph: a has edges in from c and f, out to b.
    in_degrees, out_degrees = count_degrees(direction.source.graph)
    assert (in_degrees[Node("a", "n")], out_degrees[Node("a", "n")]) == (2, 1)
    held = make_held_values(direction, "degrees_held", [0, 4])
    assert held == [[1, 1], [1, 1], [2, 1], [1, 1]]
    assert make_held_values(direction, "core_only", [0, 2]) == [[1, 1], [1, 0]]


def test_coverage_share_by_hand():
    # Main: every candidate is kept: 1. Core only: a and b hold 0.5 + 0.25
    # of the 1.0 of a, b and c.
    direction = make_example_direction()
    everyone = [0, 1, 2, 3, 4]
    assert find_coverage_share(direction, everyone, everyone) == pytest.approx(
        1.0, abs=1e-12
    )
    assert find_coverage_share(direction, [0, 1, 2], [0, 1]) == pytest.approx(
        0.75, abs=1e-12
    )


def test_main_analysis_by_hand():
    # Grounding shares a 0.5, b 0.25, c 0.25, d 0.5, e 0.5 (sum 2).
    # Translation shares: a 1 - 0.5 = 0.5, b 1 - 0.75 = 0.25,
    # c 1 - 1 * 0.5 = 0.5, d 0.25, e 0.
    # Overlap (0.25 + 0.0625 + 0.125 + 0.125 + 0) / 2 = 0.28125.
    # One cell (equal sense and translation counts): mean = 1.5 / 5 / 1 =
    # 0.3; largest = (0 + 0.0625 + 0.125 + 0.25 + 0.25) / 2 = 0.34375;
    # index (0.28125 - 0.3) / (0.34375 - 0.3) = -3/7.
    direction = make_example_direction()
    generators = (random.Random(1), random.Random(2))
    row = run_analysis(direction, ("main_cells", 5), RunCounts(30, 5), generators)
    assert (row.cycle_node_count, row.source_node_count, row.cell_count) == (5, 5, 1)
    assert row.measures.overlap == pytest.approx(0.28125, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(0.3, abs=1e-12)
    assert row.measures.largest_overlap == pytest.approx(0.34375, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(-3 / 7, abs=1e-12)
    assert row.coverage_share == pytest.approx(1.0, abs=1e-12)


def test_core_only_analysis_by_hand():
    # Kept a and b, grounding shares 0.5 and 0.25 (sum 0.75); translation
    # shares from the Core alone 0.5 and 0.25. Overlap (0.25 + 0.0625) /
    # 0.75 = 5/12, the largest possible: index 1. Mean 0.75 / 2 = 0.375.
    direction = make_example_direction()
    prepared = prepare_analysis(direction, "core_only", 5)
    assert prepared.kept == [0, 1]
    assert prepared.target.exact_none.tolist() == [1.0, 1.0]
    generators = (random.Random(1), random.Random(2))
    row = run_analysis(direction, ("core_only", 5), RunCounts(30, 5), generators)
    assert row.measures.overlap == pytest.approx(5 / 12, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(0.375, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(1.0, abs=1e-12)
    assert row.coverage_share == pytest.approx(0.75, abs=1e-12)


def test_cells_are_described_by_count_median_and_small_cells():
    # Sizes 1, 4, 2: median 2; nodes in cells of at most 3: 1 + 2 = 3.
    assert describe_cells([[0], [1, 2, 3, 4], [5, 6]]) == (3, 2.0, 3)


def test_the_analyses_of_the_main_comparison():
    main = [
        ("main_cells", 5),
        ("main_cells", 10),
        ("degrees_held", 3),
        ("core_only", 5),
    ]
    assert list_analyses(MAIN_COMPARISON, "penalty_8") == main
    assert list_analyses(MAIN_COMPARISON, "penalty_16") == main
    assert list_analyses(MAIN_COMPARISON, "random_order") == [("main_cells", 5)]
    with pytest.raises(ValueError, match="unknown comparison"):
        list_analyses("other_comparison", "penalty_8")


def make_english_direction():
    """Return the English variant's direction from pwn/shared to pwn/all."""
    source, target = make_english_example_languages()
    return make_direction("shared_to_all", source, target, SAME_HEADWORD_TRANSLATION)


def test_an_english_direction_translates_by_the_same_headword():
    # By hand: a to e are nodes of both graphs, so each is its own
    # translation; a is not paired with g, which shares its synset. Back
    # from pwn/all, g is no node of pwn/shared: no translation.
    direction = make_english_direction()
    assert direction.translations == tuple(
        (node,) for node in nodes("a", "b", "c", "d", "e")
    )
    source, target = make_english_example_languages()
    back = make_direction("all_to_shared", target, source, SAME_HEADWORD_TRANSLATION)
    g_position = back.source.cycle_nodes.index(Node("g", "n"))
    assert back.translations[g_position] == ()


def test_an_english_main_analysis_by_hand():
    # Grounding shares a 0.5, b 0.25, c 0.25, d 0.5, e 0.5 (sum 2). Target
    # snapshots {a},{b} and {c},{a}: none of a 0.5 and 0.5, so share 0.5;
    # b 1 - 0.75 = 0.25; c 0.25; d 0.5 (its pair with g); e lies on no
    # target cycle: 0. Overlap (0.25 + 0.0625 + 0.0625 + 0.25 + 0) / 2 =
    # 0.3125. One cell (one translation each): mean 1.5 / 5 = 0.3; largest
    # (0.25 + 0.25 + 0.125 + 0.0625 + 0) / 2 = 0.34375; index
    # (0.3125 - 0.3) / (0.34375 - 0.3) = 2/7.
    direction = make_english_direction()
    generators = (random.Random(1), random.Random(2))
    row = run_analysis(direction, ("main_cells", 5), RunCounts(30, 5), generators)
    assert (row.cycle_node_count, row.source_node_count, row.cell_count) == (5, 5, 1)
    assert row.measures.overlap == pytest.approx(0.3125, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(0.3, abs=1e-12)
    assert row.measures.largest_overlap == pytest.approx(0.34375, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(2 / 7, abs=1e-12)


def test_an_english_core_only_analysis_by_hand():
    # Kept a, b, c (all in the target Core), shares 0.5, 0.25, 0.25 (sum 1)
    # and translation shares the same: overlap 0.375, the largest possible;
    # mean 1 / 3: index 1.
    direction = make_english_direction()
    generators = (random.Random(1), random.Random(2))
    row = run_analysis(direction, ("core_only", 5), RunCounts(30, 5), generators)
    assert row.source_node_count == 3
    assert row.measures.overlap == pytest.approx(0.375, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(1 / 3, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(1.0, abs=1e-12)


def test_the_english_comparisons_run_the_main_analyses_under_their_names():
    main = list_analyses(MAIN_COMPARISON, "penalty_8")
    for comparison in [
        WIKTIONARY_SHARED,
        SENSE_RANGE,
        SENSE_RANGE_SYNSETS,
        WIKTIONARY_JWN,
        WIKTIONARY_SHARED_SYNSETS,
    ]:
        assert list_analyses(comparison, "penalty_8") == main
        assert list_analyses(comparison, "random_order") == [("main_cells", 5)]
    assert sorted(DIRECTION_NAMES) == sorted(COMPARISON_GRAPHS)
    assert DIRECTION_NAMES[MAIN_COMPARISON] == ("pwn_to_jwn", "jwn_to_pwn")
    assert DIRECTION_NAMES[WIKTIONARY_SHARED] == ("pwn_to_wkt", "wkt_to_pwn")
    assert DIRECTION_NAMES[SENSE_RANGE] == ("shared_to_all", "all_to_shared")
    assert DIRECTION_NAMES[WIKTIONARY_JWN] == ("wkt_to_jwn", "jwn_to_wkt")
    assert DIRECTION_NAMES[WIKTIONARY_SHARED_SYNSETS] == ("pwn_to_wkt", "wkt_to_pwn")


def test_the_same_graphs_by_synset_translate_by_shared_synsets():
    # By hand from the English variant: source a has synset 1, which target
    # g has (target a has 11); no other source synset (2 to 5) is in the
    # target. So by synsets only a has a translation, and it is g.
    source, target = make_english_example_languages()
    direction = make_direction("shared_to_all", source, target, SYNSET_TRANSLATION)
    assert direction.translations == ((Node("g", "n"),), (), (), (), ())


def test_each_comparison_names_its_kind_of_translation_and_the_wrong_kinds_stop():
    assert TRANSLATION_KINDS[MAIN_COMPARISON] == SYNSET_TRANSLATION
    assert TRANSLATION_KINDS[SENSE_RANGE] == SAME_HEADWORD_TRANSLATION
    assert TRANSLATION_KINDS[SENSE_RANGE_SYNSETS] == SYNSET_TRANSLATION
    assert sorted(TRANSLATION_KINDS) == sorted(COMPARISON_GRAPHS)
    source, target = make_example_languages()  # pwn/shared and jwn/all
    with pytest.raises(ValueError, match="between two languages"):
        make_direction("pwn_to_jwn", source, target, SAME_HEADWORD_TRANSLATION)
    with pytest.raises(ValueError, match="unknown kind"):
        make_direction("pwn_to_jwn", source, target, "lemma")
    # Wiktionary's synsets number senses: matching them is refused.
    english_source, english_target = make_english_example_languages()
    wiktionary_graph = replace(
        english_target.graph, graph_id=GraphId("wkt", "pwn_all", "L1")
    )
    wiktionary = replace(english_target, graph=wiktionary_graph)
    with pytest.raises(ValueError, match="Wiktionary synsets"):
        make_direction("pwn_to_wkt", english_source, wiktionary, SYNSET_TRANSLATION)
    make_direction("pwn_to_wkt", english_source, wiktionary, SAME_HEADWORD_TRANSLATION)


def make_wiktionary_languages():
    """Return the example's source as Wiktionary, its JWN target and PWN senses.

    The copy keeps the source's graph and snapshots, with the Wiktionary
    synsets of comparison_example (101 to 106). The PWN senses are the
    source's without e's, plus a PWN headword h (synset 7) that is no
    Wiktionary node.
    """
    source, target = make_example_languages()
    wiktionary_graph = replace(source.graph, graph_id=WIKTIONARY_ID)
    wiktionary = replace(
        source, graph=wiktionary_graph, senses=make_senses(WIKTIONARY_SYNSETS)
    )
    pwn_senses = [sense for sense in source.senses if sense.node.lemma != "e"]
    pwn_senses.append(Sense(Node("h", "n"), "00000007-n"))
    return wiktionary, target, tuple(pwn_senses)


def test_wiktionary_nodes_take_the_pwn_senses_of_the_same_headword():
    # By hand: a, b, c, d and f are PWN nodes and take synsets 1, 2, 3, 4
    # and 6; e is no PWN node here and takes none; h is no Wiktionary node.
    wiktionary, _, pwn_senses = make_wiktionary_languages()
    lent_senses = lend_pwn_senses(wiktionary.senses, pwn_senses)
    assert lent_senses == make_senses(
        {"a": [1], "b": [2], "c": [3], "d": [4], "f": [6]}
    )


def test_wiktionary_and_jwn_translate_through_pwn_headwords():
    # wkt_to_jwn, by hand from the example's JWN synsets (x 1, y 2 and 4,
    # z 9, u 3, v 8, w 5): a (synset 1) -> x, b (2) -> y, c (3) -> u,
    # d (4) -> y; e took no PWN sense, so none (with it, synset 5 -> w).
    # The Wiktionary synsets 101 to 106 match nothing.
    wiktionary, target, pwn_senses = make_wiktionary_languages()
    direction = make_direction(
        "wkt_to_jwn", wiktionary, target, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert direction.translations == (
        nodes("x"),
        nodes("y"),
        nodes("u"),
        nodes("y"),
        (),
    )
    # jwn_to_wkt: cycle nodes u, v, x, y, z: u (3) -> c, v (8) none,
    # x (1) -> a, y (2, 4) -> b and d, z (9) none.
    back = make_direction(
        "jwn_to_wkt", target, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert back.source.cycle_nodes == nodes("u", "v", "x", "y", "z")
    assert back.translations == (nodes("c"), (), nodes("a"), nodes("b", "d"), ())


def test_pwn_headwords_are_lent_only_to_wiktionary_and_need_pwn_senses():
    assert TRANSLATION_KINDS[WIKTIONARY_JWN] == PWN_HEADWORD_TRANSLATION
    assert TRANSLATION_KINDS[WIKTIONARY_SHARED_SYNSETS] == PWN_HEADWORD_TRANSLATION
    pwn_shared = GraphId("pwn", "shared", "L1")
    assert {
        WIKTIONARY_JWN: pwn_shared,
        WIKTIONARY_SHARED_SYNSETS: pwn_shared,
    } == PWN_SENSE_GRAPHS
    wiktionary, target, pwn_senses = make_wiktionary_languages()
    with pytest.raises(ValueError, match="need the senses of a PWN graph"):
        make_direction("wkt_to_jwn", wiktionary, target, PWN_HEADWORD_TRANSLATION)
    # Without a Wiktionary graph there is nothing to lend to; the similar
    # pair with Wiktionary is accepted in the next test.
    source, _ = make_example_languages()  # pwn/shared and jwn/all
    with pytest.raises(ValueError, match="lent only to Wiktionary"):
        make_direction(
            "pwn_to_jwn", source, target, PWN_HEADWORD_TRANSLATION, pwn_senses
        )


def test_pwn_headwords_translate_only_between_the_graphs_they_were_made_for():
    # wkt/pwn_shared/L1 with jwn/all/L1 is accepted (the test above);
    # the same graphs named wkt/pwn_all/L1, or with pwn/all/L1 in place of
    # pwn/shared/L1, would take the senses of a graph they were not made
    # from, so they are refused.
    wiktionary, target, pwn_senses = make_wiktionary_languages()
    make_direction(
        "wkt_to_jwn", wiktionary, target, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    other_wiktionary_id = GraphId("wkt", "pwn_all", "L1")
    other_wiktionary = replace(
        wiktionary, graph=replace(wiktionary.graph, graph_id=other_wiktionary_id)
    )
    with pytest.raises(ValueError, match="do not translate between"):
        make_direction(
            "wkt_to_jwn", other_wiktionary, target, PWN_HEADWORD_TRANSLATION, pwn_senses
        )
    source, _ = make_example_languages()
    pwn_all = replace(
        source, graph=replace(source.graph, graph_id=GraphId("pwn", "all", "L1"))
    )
    with pytest.raises(ValueError, match="do not translate between"):
        make_direction(
            "pwn_to_wkt", pwn_all, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
        )


def test_pwn_and_wiktionary_translate_through_pwn_headwords():
    # By hand: the Wiktionary nodes a, b, c, d take the PWN synsets 1, 2,
    # 3, 4 of the same headwords; e takes none (it is no PWN headword in
    # pwn_senses). pwn_to_wkt: PWN a (synset 1) -> Wiktionary a, and so on;
    # PWN e (synset 5) finds no Wiktionary node with synset 5. wkt_to_pwn
    # is the same pairs read back; Wiktionary e has no synset, so none.
    wiktionary, _, pwn_senses = make_wiktionary_languages()
    source, _ = make_example_languages()  # pwn/shared
    forth = make_direction(
        "pwn_to_wkt", source, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert forth.translations == (nodes("a"), nodes("b"), nodes("c"), nodes("d"), ())
    back = make_direction(
        "wkt_to_pwn", wiktionary, source, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert back.translations == (nodes("a"), nodes("b"), nodes("c"), nodes("d"), ())
    # Wiktionary against itself lends on both sides: the same pairs.
    itself = make_direction(
        "self", wiktionary, wiktionary, PWN_HEADWORD_TRANSLATION, pwn_senses
    )
    assert itself.translations == forth.translations


def make_graph_with_verb(graph_id, edge_pairs, synsets_by_lemma, verb_lemma):
    """Make a graph and its senses in which one lemma is a verb, the rest nouns."""
    graph_nodes = {}
    for lemma in synsets_by_lemma:
        graph_nodes[lemma] = Node(lemma, "v" if lemma == verb_lemma else "n")
    edges = []
    for source_lemma, target_lemma in edge_pairs:
        edges.append(Edge(graph_nodes[source_lemma], graph_nodes[target_lemma]))
    senses = []
    for lemma, numbers in synsets_by_lemma.items():
        node = graph_nodes[lemma]
        for number in numbers:
            senses.append(Sense(node, f"{number:08d}-{node.pos}"))
    graph = DefinitionGraph(
        graph_id,
        tuple(sorted(graph_nodes.values(), key=get_node_sort_key)),
        tuple(sorted(edges, key=get_edge_sort_key)),
    )
    return graph, tuple(sorted(senses, key=get_sense_sort_key))


def make_verb_e_direction():
    """Return the example's direction with source e and target w made verbs.

    The edges and synset numbers are those of comparison_example, so the
    source has two parts of speech and the translations stay a -> x,
    b -> y, c -> u, d -> y, e -> w (synset 5, now a verb synset).
    """
    source_graph, source_senses = make_graph_with_verb(
        SOURCE_ID, SOURCE_EDGES, SOURCE_SYNSETS, "e"
    )
    target_graph, target_senses = make_graph_with_verb(
        TARGET_ID, TARGET_EDGES, TARGET_SYNSETS, "w"
    )
    source = make_language(source_graph, source_senses, 8, make_snapshots(SOURCE_ROWS))
    target = make_language(target_graph, target_senses, 8, make_snapshots(TARGET_ROWS))
    return make_direction("pwn_to_jwn", source, target, SYNSET_TRANSLATION)


def test_the_cell_rule_analyses():
    assert CELL_RULE_ANALYSES == (
        ("main_cells", 3),
        ("degrees_held", 5),
        ("pos_only", 1),
        ("no_cells", 1),
    )


def test_part_of_speech_alone_and_no_cells_by_hand():
    # Cycle nodes a, b, c, d (nouns) and e (verb); every one is kept. The
    # grounding and translation shares are those of
    # test_main_analysis_by_hand: g = 0.5, 0.25, 0.25, 0.5, 0.5 and
    # t = 0.5, 0.25, 0.5, 0.25, 0 (sum of g 2, overlap 0.28125).
    direction = make_verb_e_direction()
    assert make_held_values(direction, "pos_only", [0, 1]) == []
    assert make_held_values(direction, "no_cells", [0, 1]) == []
    # pos_only: the nouns a-d and the verb e. Mean (1.5 * 0.375 + 0.5 * 0)
    # / 2 = 0.28125; largest (0.25 * 0.25 + 0.25 * 0.25 + 0.5 * 0.5 +
    # 0.5 * 0.5 + 0) / 2 = 0.3125; index (0.28125 - 0.28125) / 0.03125 = 0.
    pos_only = prepare_analysis(direction, "pos_only", 1)
    assert pos_only.cells == [[0, 1, 2, 3], [4]]
    assert pos_only.cell_keys == [("n",), ("v",)]
    generators = (random.Random(1), random.Random(2))
    row = run_analysis(direction, ("pos_only", 1), RunCounts(30, 5), generators)
    assert row.measures.overlap == pytest.approx(0.28125, abs=1e-12)
    assert row.measures.shuffle_mean == pytest.approx(0.28125, abs=1e-12)
    assert row.measures.largest_overlap == pytest.approx(0.3125, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(0.0, abs=1e-12)
    # no_cells: one cell of all five, as in test_main_analysis_by_hand:
    # mean 0.3, largest 0.34375, index -3/7.
    no_cells = prepare_analysis(direction, "no_cells", 1)
    assert no_cells.cells == [[0, 1, 2, 3, 4]]
    assert no_cells.cell_keys == [("all",)]
    row = run_analysis(direction, ("no_cells", 1), RunCounts(30, 5), generators)
    assert row.measures.shuffle_mean == pytest.approx(0.3, abs=1e-12)
    assert row.measures.largest_overlap == pytest.approx(0.34375, abs=1e-12)
    assert row.measures.preservation_index == pytest.approx(-3 / 7, abs=1e-12)


def test_allowed_nodes_get_bands_made_among_themselves():
    # degrees_held, 5 bands. In-degrees: a 2 (from c and f), b, c, d, e 1;
    # out-degrees all 1; sense and translation counts all 1. Among a-e, a
    # has 4 smaller in-degrees: band 5 * 4 // 5 = 4. Among a and b only, a
    # has 1 smaller: band 5 * 1 // 2 = 2. The cells are made among the
    # allowed nodes, and the shares follow them.
    direction = make_example_direction()
    everyone = prepare_analysis(direction, "degrees_held", 5)
    assert everyone.cell_keys == [("n", 0, 0, 0, 0), ("n", 0, 0, 4, 0)]
    assert everyone.cells == [[1, 2, 3, 4], [0]]
    allowed = frozenset(nodes("a", "b"))
    limited = prepare_analysis(direction, "degrees_held", 5, allowed)
    assert limited.kept == [0, 1]
    assert limited.cell_keys == [("n", 0, 0, 0, 0), ("n", 0, 0, 2, 0)]
    assert limited.cells == [[1], [0]]
    assert limited.source.core_columns.tolist() == [0, 1]
    # A node outside the analysis's own kept nodes is never added: e is not
    # in the target Core, so core_only does not keep it even when allowed.
    core_limited = prepare_analysis(direction, "core_only", 5, frozenset(nodes("e")))
    assert core_limited.kept == []


def test_the_graphs_of_a_named_direction():
    pwn = GraphId("pwn", "shared", "L1")
    jwn = GraphId("jwn", "all", "L1")
    assert find_direction_graphs(MAIN_COMPARISON, "pwn_to_jwn") == (pwn, jwn)
    assert find_direction_graphs(MAIN_COMPARISON, "jwn_to_pwn") == (jwn, pwn)
    with pytest.raises(ValueError, match="has no direction"):
        find_direction_graphs(MAIN_COMPARISON, "pwn_to_wkt")
    with pytest.raises(ValueError, match="unknown comparison"):
        find_direction_graphs("other_comparison", "pwn_to_jwn")
