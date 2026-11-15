"""Tests for src/defgraph/graph/checks.py on the sample graphs.

Every sample graph satisfies every property (tests/graph_sample/README).
Each test below breaks one property with one change to a sample graph and
asserts that exactly that property is reported, so a check that also fires
on a good graph, or not on a bad one, fails here.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from defgraph.graph.checks import (
    PROBLEMS_SHOWN_PER_PROPERTY,
    ProblemList,
    check_first,
    check_graph,
    check_jwn_synsets_in_pwn,
    check_l0_and_l1,
    check_pwn_headwords,
    check_selection,
    check_shared,
    check_wiktionary_graphs,
    check_wordnet_graphs,
)
from defgraph.graph.graph_io import read_graph_parts
from defgraph.graph.types import (
    ALL_GRAPH_IDS,
    WIKTIONARY_GRAPH_IDS,
    Edge,
    Mention,
    Node,
    Sense,
    get_edge_sort_key,
    get_mention_sort_key,
    get_sense_sort_key,
    parse_graph_path,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "graph_sample"


def read_sample(path):
    return read_graph_parts(SAMPLE_DIR, parse_graph_path(path))


def replace_records(parts, **changes):
    """Return a copy of the parts with some files replaced."""
    return replace(parts, **changes)


def replace_graph(parts, **changes):
    """Return a copy of the parts with the nodes or edges replaced."""
    return replace(parts, graph=replace(parts.graph, **changes))


def test_every_sample_graph_and_every_relation_holds():
    parts_by_id = {}
    for graph_id in ALL_GRAPH_IDS:
        parts_by_id[graph_id] = read_graph_parts(SAMPLE_DIR, graph_id)
        assert check_graph(parts_by_id[graph_id]).is_empty()
    assert check_wordnet_graphs(parts_by_id).is_empty()
    wiktionary_parts_by_id, pwn_graphs = read_wiktionary_sample()
    assert check_wiktionary_graphs(wiktionary_parts_by_id, pwn_graphs).is_empty()


def test_graph_1_a_node_without_a_sense():
    # o'clock has no edge, so dropping it from the nodes breaks only the
    # rule that the nodes are the headwords of the senses.
    parts = read_sample("pwn/all/L1")
    nodes = tuple(node for node in parts.graph.nodes if node != Node("o'clock", "r"))
    problems = check_graph(replace_graph(parts, nodes=nodes))
    assert problems.counts == {"graph-1": 1}


def test_graph_2_a_sense_whose_synset_has_no_segment():
    # 00000120-a ("of high temperature") has no mention; without its
    # segment only graph-2 breaks.
    parts = read_sample("pwn/all/L1")
    kept_segments = []
    for segment in parts.segments:
        if segment.synset != "00000120-a":
            kept_segments.append(segment)
    problems = check_graph(replace_records(parts, segments=tuple(kept_segments)))
    assert problems.counts == {"graph-2": 1}


def test_graph_3_a_surface_that_is_not_the_span():
    # "animal" at 3-9 of "an animal or anything that can move", misspelled
    # with the same length: the edges stay, only graph-3 breaks.
    parts = read_sample("pwn/all/L1")
    first = parts.mentions[0]
    assert first.surface == "animal"
    mentions = (replace(first, surface="anemal"), *parts.mentions[1:])
    problems = check_graph(replace_records(parts, mentions=mentions))
    assert problems.counts == {"graph-3": 1}


def test_graph_3_a_mention_in_a_segment_that_does_not_exist():
    parts = read_sample("pwn/all/L1")
    moved = replace(parts.mentions[0], segment_index=5)
    mentions = tuple(sorted([moved, *parts.mentions[1:]], key=get_mention_sort_key))
    problems = check_graph(replace_records(parts, mentions=mentions))
    assert problems.counts == {"graph-3": 1}


def test_graph_3_a_mention_of_a_headword_that_is_no_node():
    # The mention of animal at 3-9 in 00000010-n (the synset of thing),
    # made to stand for cat, which is no node; its surface still spells
    # its span. By hand: graph-3 breaks once (the headword is no node).
    # graph-5 breaks twice: that mention was the only one of animal in a
    # definition of thing, so the formula now gives cat -> thing, which
    # edges.tsv lacks, and no longer animal -> thing, which it has.
    parts = read_sample("pwn/all/L1")
    cat = replace(parts.mentions[0], node=Node("cat", "n"))
    assert (cat.start, cat.end, cat.surface) == (3, 9, "animal")
    mentions = (cat, *parts.mentions[1:])
    problems = check_graph(replace_records(parts, mentions=mentions))
    assert problems.counts == {"graph-3": 1, "graph-5": 2}


def test_graph_4_two_mentions_sharing_characters():
    # In "not a hot dog" (00000040-n, segment 2) L1 mentions "hot dog" at
    # 6-13. Add "dog" at 10-13: it overlaps. It also adds the edge
    # dog -> domestic_dog (dog -> dog is a self-reference), which is added
    # too, so that only graph-4 breaks.
    parts = read_sample("pwn/all/L1")
    dog, domestic_dog = Node("dog", "n"), Node("domestic_dog", "n")
    extra = Mention("00000040-n", 2, 10, 13, "dog", dog)
    mentions = tuple(sorted([*parts.mentions, extra], key=get_mention_sort_key))
    edges = tuple(
        sorted([*parts.graph.edges, Edge(dog, domestic_dog)], key=get_edge_sort_key)
    )
    changed = replace_graph(replace_records(parts, mentions=mentions), edges=edges)
    assert check_graph(changed).counts == {"graph-4": 1}


def test_graph_4_counts_each_mention_inside_a_longer_one():
    # "a hot sausage in a bun" (00000110-n, the synset of hot_dog) has the
    # mentions hot at 2-5 and sausage at 6-13. Add "a hot sausage" at 0-13
    # for hot_dog: a self-reference, so the edges stay. By hand, hot and
    # sausage both share characters with it, and not with each other
    # (5 <= 6): two mentions break graph-4.
    parts = read_sample("pwn/all/L1")
    extra = Mention("00000110-n", 0, 0, 13, "a hot sausage", Node("hot_dog", "n"))
    mentions = tuple(sorted([*parts.mentions, extra], key=get_mention_sort_key))
    assert check_graph(replace_records(parts, mentions=mentions)).counts == {
        "graph-4": 2
    }


def test_graph_5_an_edge_the_formula_does_not_give_and_one_it_misses():
    parts = read_sample("pwn/all/L1")
    thing_dog = Edge(Node("thing", "n"), Node("dog", "n"))
    edges = tuple(edge for edge in parts.graph.edges if edge != thing_dog)
    assert check_graph(replace_graph(parts, edges=edges)).counts == {"graph-5": 1}
    extra = Edge(Node("tree", "n"), Node("meat", "n"))
    edges = tuple(sorted([*parts.graph.edges, extra], key=get_edge_sort_key))
    assert check_graph(replace_graph(parts, edges=edges)).counts == {"graph-5": 1}


def test_graph_5_is_reported_when_the_formula_cannot_be_applied():
    # A mention in a synset no sense has: graph-3 (no such segment) and
    # graph-5 (no formula) are both broken, and both are reported.
    parts = read_sample("pwn/all/L1")
    moved = replace(parts.mentions[0], synset="00000999-n")
    mentions = tuple(sorted([*parts.mentions[1:], moved], key=get_mention_sort_key))
    problems = check_graph(replace_records(parts, mentions=mentions))
    assert problems.counts == {"graph-3": 1, "graph-5": 1}


def test_across_1_l0_and_l1_with_different_nodes():
    l0, l1 = read_sample("pwn/all/L0"), read_sample("pwn/all/L1")
    assert check_l0_and_l1(l0, l1).is_empty()
    nodes = tuple(node for node in l1.graph.nodes if node != Node("o'clock", "r"))
    assert check_l0_and_l1(l0, replace_graph(l1, nodes=nodes)).counts == {"across-1": 1}


def test_across_2_a_sense_the_all_graph_does_not_have():
    all_parts, first = read_sample("pwn/all/L1"), read_sample("pwn/first/L1")
    extra = Sense(Node("dog", "n"), "00000999-n")
    senses = tuple(sorted([*first.senses, extra], key=get_sense_sort_key))
    problems = check_selection(all_parts, replace_records(first, senses=senses))
    assert problems.counts == {"across-2": 1}


def test_across_3_a_segment_missing_from_a_selection():
    all_parts, shared = read_sample("pwn/all/L1"), read_sample("pwn/shared/L1")
    assert check_selection(all_parts, shared).is_empty()
    segments = shared.segments[1:]
    problems = check_selection(all_parts, replace_records(shared, segments=segments))
    assert problems.counts == {"across-3": 1}


def test_across_4_a_mention_missing_from_a_selection():
    all_parts, checked = read_sample("jwn/all/L0"), read_sample("jwn/checked/L0")
    assert check_selection(all_parts, checked).is_empty()
    mentions = checked.mentions[1:]
    problems = check_selection(all_parts, replace_records(checked, mentions=mentions))
    assert problems.counts == {"across-4": 1}


def test_across_5_a_first_graph_keeping_two_senses_of_a_headword():
    all_parts, first = read_sample("pwn/all/L0"), read_sample("pwn/first/L0")
    assert check_first(all_parts, first).is_empty()
    second_sense = Sense(Node("dog", "n"), "00000050-n")
    senses = tuple(sorted([*first.senses, second_sense], key=get_sense_sort_key))
    problems = check_first(all_parts, replace_records(first, senses=senses))
    assert problems.counts == {"across-5": 1}


def test_across_5_a_first_graph_keeping_no_sense_of_a_headword():
    # o'clock has one sense, 00000140-r. Without it the node has 0 senses:
    # one break of across-5 (graph-1 is not part of check_first).
    all_parts, first = read_sample("pwn/all/L0"), read_sample("pwn/first/L0")
    senses = []
    for sense in first.senses:
        if sense.node != Node("o'clock", "r"):
            senses.append(sense)
    assert len(senses) == len(first.senses) - 1
    changed = replace_records(first, senses=tuple(senses))
    assert check_first(all_parts, changed).counts == {"across-5": 1}


def test_across_6_a_shared_sense_whose_synset_has_no_jwn_sense():
    pwn_all, shared, jwn_all = (
        read_sample("pwn/all/L0"),
        read_sample("pwn/shared/L0"),
        read_sample("jwn/all/L0"),
    )
    assert check_shared(pwn_all, shared, jwn_all).is_empty()
    # 00000050-n (dog's second sense) has no Japanese word.
    extra = Sense(Node("dog", "n"), "00000050-n")
    senses = tuple(sorted([*shared.senses, extra], key=get_sense_sort_key))
    problems = check_shared(pwn_all, replace_records(shared, senses=senses), jwn_all)
    assert problems.counts == {"across-6": 1}


def test_across_7_a_jwn_synset_that_pwn_does_not_have():
    jwn_all, pwn_all = read_sample("jwn/all/L0"), read_sample("pwn/all/L0")
    assert check_jwn_synsets_in_pwn(jwn_all, pwn_all).is_empty()
    extra = Sense(Node("犬", "n"), "00000999-n")
    senses = tuple(sorted([*jwn_all.senses, extra], key=get_sense_sort_key))
    problems = check_jwn_synsets_in_pwn(
        replace_records(jwn_all, senses=senses), pwn_all
    )
    assert problems.counts == {"across-7": 1}


def test_graph_6_a_wiktionary_synset_with_two_senses():
    # By hand: giving thing a second sense in animal's synset 00000001-n
    # adds no edge (the only mention there is thing itself), so only
    # graph-6 breaks.
    parts = read_sample("wkt/all/L1")
    extra = Sense(Node("thing", "n"), "00000001-n")
    senses = tuple(sorted([*parts.senses, extra], key=get_sense_sort_key))
    problems = check_graph(replace_records(parts, senses=senses))
    assert problems.counts == {"graph-6": 1}


def test_graph_6_is_not_asked_of_a_wordnet_synset_with_two_senses():
    # PWN 00000040-n holds dog and domestic_dog (README), as a synset may.
    parts = read_sample("pwn/all/L1")
    shared_synset_senses = []
    for sense in parts.senses:
        if sense.synset == "00000040-n":
            shared_synset_senses.append(sense)
    assert len(shared_synset_senses) == 2
    assert check_graph(parts).is_empty()


def respell_puppy(parts, lemma):
    """Return the parts with the node puppy spelled `lemma` everywhere.

    puppy has one sense, one edge (from dog) and no mention, and each
    spelling used below sorts where puppy does, so no order changes.
    """
    puppy, respelled = Node("puppy", "n"), Node(lemma, "n")
    nodes = []
    for node in parts.graph.nodes:
        nodes.append(respelled if node == puppy else node)
    edges = []
    for edge in parts.graph.edges:
        edges.append(Edge(edge.source, respelled) if edge.target == puppy else edge)
    senses = []
    for sense in parts.senses:
        senses.append(Sense(respelled, sense.synset) if sense.node == puppy else sense)
    changed = replace_graph(parts, nodes=tuple(nodes), edges=tuple(edges))
    return replace_records(changed, senses=tuple(senses))


@pytest.mark.parametrize("lemma", ["puppY", "puppé", "pup py"])
def test_graph_7_a_wiktionary_lemma_not_spelled_like_pwn(lemma):
    parts = read_sample("wkt/all/L1")
    assert check_graph(respell_puppy(parts, "puppy")).is_empty()
    problems = check_graph(respell_puppy(parts, lemma))
    assert problems.counts == {"graph-7": 1}


def test_graph_7_is_not_asked_of_a_wordnet_lemma():
    # o'clock has one sense and no edge or mention in pwn/all; spelled
    # O'clock it still sorts first among the adverbs.
    parts = read_sample("pwn/all/L1")
    clock, capital = Node("o'clock", "r"), Node("O'clock", "r")
    nodes = []
    for node in parts.graph.nodes:
        nodes.append(capital if node == clock else node)
    senses = []
    for sense in parts.senses:
        senses.append(Sense(capital, sense.synset) if sense.node == clock else sense)
    changed = replace_records(
        replace_graph(parts, nodes=tuple(nodes)), senses=tuple(senses)
    )
    assert check_graph(changed).is_empty()


def test_across_8_a_wiktionary_selection_missing_a_sense_of_a_pwn_node():
    wkt_all, shared = read_sample("wkt/all/L1"), read_sample("wkt/pwn_shared/L1")
    pwn_shared = read_sample("pwn/shared/L1").graph
    assert check_pwn_headwords(wkt_all, shared, pwn_shared).is_empty()
    # dog is a node of pwn/shared, so both its Wiktionary senses are kept,
    # also 00000004-n, which means a hot dog.
    senses = []
    for sense in shared.senses:
        if sense.synset != "00000004-n":
            senses.append(sense)
    assert len(senses) == len(shared.senses) - 1
    changed = replace_records(shared, senses=tuple(senses))
    problems = check_pwn_headwords(wkt_all, changed, pwn_shared)
    assert problems.counts == {"across-8": 1}


def test_across_8_a_wiktionary_selection_keeping_a_headword_pwn_lacks():
    wkt_all, pwn_all = read_sample("wkt/all/L0"), read_sample("wkt/pwn_all/L0")
    pwn_graph = read_sample("pwn/all/L0").graph
    assert check_pwn_headwords(wkt_all, pwn_all, pwn_graph).is_empty()
    # By hand: puppy (00000006-n) is no node of the PWN sample.
    extra = Sense(Node("puppy", "n"), "00000006-n")
    senses = tuple(sorted([*pwn_all.senses, extra], key=get_sense_sort_key))
    changed = replace_records(pwn_all, senses=senses)
    problems = check_pwn_headwords(wkt_all, changed, pwn_graph)
    assert problems.counts == {"across-8": 1}


def test_check_wordnet_graphs_finds_a_broken_relation_and_needs_every_graph():
    parts_by_id = {}
    for graph_id in ALL_GRAPH_IDS:
        parts_by_id[graph_id] = read_graph_parts(SAMPLE_DIR, graph_id)
    first_l1 = parse_graph_path("pwn/first/L1")
    first = parts_by_id[first_l1]
    second_sense = Sense(Node("dog", "n"), "00000050-n")
    senses = tuple(sorted([*first.senses, second_sense], key=get_sense_sort_key))
    parts_by_id[first_l1] = replace_records(first, senses=senses)
    # The extra sense breaks graph-2 (its synset has no segment in
    # pwn/first), across-1 (L0 and L1 differ), across-3 and across-4 (the
    # all graph has a segment and a mention in that synset) and across-5
    # (two senses of dog).
    problems = check_wordnet_graphs(parts_by_id)
    assert sorted(problems.counts) == [
        "across-1",
        "across-3",
        "across-4",
        "across-5",
        "graph-2",
    ]
    del parts_by_id[first_l1]
    with pytest.raises(ValueError, match="missing graph: pwn/first/L1"):
        check_wordnet_graphs(parts_by_id)


def read_wiktionary_sample():
    """Read the six Wiktionary sample graphs and the PWN graphs they need."""
    parts_by_id = {}
    for graph_id in WIKTIONARY_GRAPH_IDS:
        parts_by_id[graph_id] = read_graph_parts(SAMPLE_DIR, graph_id)
    pwn_graphs = {}
    for path in ["pwn/all/L0", "pwn/all/L1", "pwn/shared/L0", "pwn/shared/L1"]:
        pwn_graphs[parse_graph_path(path)] = read_sample(path).graph
    return parts_by_id, pwn_graphs


def test_check_wiktionary_graphs_finds_a_broken_relation_and_needs_every_graph():
    parts_by_id, pwn_graphs = read_wiktionary_sample()
    shared_l1 = parse_graph_path("wkt/pwn_shared/L1")
    shared = parts_by_id[shared_l1]
    senses = []
    for sense in shared.senses:
        if sense.synset != "00000004-n":
            senses.append(sense)
    parts_by_id[shared_l1] = replace_records(shared, senses=tuple(senses))
    # By hand: without dog's sense 00000004-n, its segment has no sense
    # (graph-2), L0 and L1 differ (across-1), the segment is not one the
    # all graph gives for the senses (across-3), and a sense of a
    # pwn/shared node is missing (across-8). No edge or mention changes:
    # in L1 that segment has no mention of a pwn/shared node.
    problems = check_wiktionary_graphs(parts_by_id, pwn_graphs)
    assert sorted(problems.counts) == ["across-1", "across-3", "across-8", "graph-2"]
    del pwn_graphs[parse_graph_path("pwn/shared/L1")]
    with pytest.raises(ValueError, match="missing graph: pwn/shared/L1"):
        check_wiktionary_graphs(parts_by_id, pwn_graphs)
    del parts_by_id[parse_graph_path("wkt/all/L0")]
    with pytest.raises(ValueError, match="missing graph: wkt/all/L0"):
        check_wiktionary_graphs(parts_by_id, pwn_graphs)


def test_the_pair_checks_refuse_graphs_that_are_no_pair():
    l0 = read_sample("jwn/all/L0")
    with pytest.raises(ValueError, match="not an L0 and L1 pair"):
        check_l0_and_l1(l0, l0)
    with pytest.raises(ValueError, match="not an all graph and a selection"):
        check_selection(l0, read_sample("jwn/checked/L1"))
    with pytest.raises(ValueError, match="not an all graph and a selection"):
        check_selection(l0, l0)


def test_the_checks_of_pwn_first_shared_and_jwn_refuse_other_graphs():
    # The other side, the right graphs, is accepted in the across-5 to
    # across-7 tests above.
    pwn_all, pwn_all_l1 = read_sample("pwn/all/L0"), read_sample("pwn/all/L1")
    first, shared = read_sample("pwn/first/L0"), read_sample("pwn/shared/L0")
    jwn_all, jwn_checked = read_sample("jwn/all/L0"), read_sample("jwn/checked/L0")
    with pytest.raises(ValueError, match="not a pwn/all and pwn/first pair"):
        check_first(pwn_all, shared)
    with pytest.raises(ValueError, match="not a pwn/all and pwn/first pair"):
        check_first(pwn_all_l1, first)
    with pytest.raises(ValueError, match="not pwn/all, pwn/shared and jwn/all"):
        check_shared(shared, shared, jwn_all)
    with pytest.raises(ValueError, match="not pwn/all, pwn/shared and jwn/all"):
        check_shared(pwn_all, shared, jwn_checked)
    with pytest.raises(ValueError, match="not a jwn/all and a pwn/all graph"):
        check_jwn_synsets_in_pwn(jwn_checked, pwn_all)
    with pytest.raises(ValueError, match="not a jwn/all and a pwn/all graph"):
        check_jwn_synsets_in_pwn(jwn_all, shared)


def test_the_check_of_pwn_headwords_refuses_other_graphs():
    # The other side, the right graphs, is accepted in the across-8 tests.
    wkt_all, wkt_pwn_all = read_sample("wkt/all/L0"), read_sample("wkt/pwn_all/L0")
    pwn_all_l0 = read_sample("pwn/all/L0").graph
    message = "not wkt/all, a Wiktionary selection and its PWN graph"
    with pytest.raises(ValueError, match=message):
        check_pwn_headwords(wkt_all, wkt_pwn_all, read_sample("pwn/shared/L0").graph)
    with pytest.raises(ValueError, match=message):
        check_pwn_headwords(wkt_all, wkt_pwn_all, read_sample("pwn/all/L1").graph)
    with pytest.raises(ValueError, match=message):
        check_pwn_headwords(wkt_pwn_all, wkt_pwn_all, pwn_all_l0)
    with pytest.raises(ValueError, match=message):
        check_pwn_headwords(wkt_all, wkt_all, pwn_all_l0)


def test_a_problem_list_counts_all_but_keeps_only_the_first_few():
    problems = ProblemList()
    for number in range(PROBLEMS_SHOWN_PER_PROPERTY + 5):
        problems.add("graph-1", "jwn/all/L0", f"problem {number:02d}")
    problems.add("graph-2", "jwn/all/L0", "one more")
    assert problems.counts == {"graph-1": PROBLEMS_SHOWN_PER_PROPERTY + 5, "graph-2": 1}
    assert len(problems.shown) == PROBLEMS_SHOWN_PER_PROPERTY + 1
    merged = ProblemList()
    merged.extend(problems)
    merged.extend(problems)
    assert merged.counts["graph-1"] == 2 * (PROBLEMS_SHOWN_PER_PROPERTY + 5)
    sorted_problems = merged.get_sorted_problems()
    assert len(sorted_problems) == PROBLEMS_SHOWN_PER_PROPERTY + 2
    assert sorted_problems[0].detail == "problem 00"
    assert not merged.is_empty()
