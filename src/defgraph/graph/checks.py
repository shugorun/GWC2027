"""The checks of docs/graph_format.md §4 for one graph and across graphs.

The file- properties are checked while reading (graph_io), and record-1
to record-4 when a record or a DefinitionGraph is made (types). This
module checks the graph- properties of one graph and the across-
properties between graphs. A check never stops at the first problem: it
counts every record that breaks each property and keeps the first few,
so that one wrong rule does not produce millions of lines.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from dataclasses import dataclass

from defgraph.graph.rules import find_edges, select_mentions, select_segments
from defgraph.graph.types import (
    MULTI_TOKEN_MATCHINGS,
    PWN_SELECTION_KEPT_BY,
    WIKTIONARY_GRAPH_IDS,
    WORDNET_GRAPH_IDS,
    DefinitionGraph,
    GraphId,
    GraphParts,
    Mention,
    Node,
    Segment,
    Sense,
    format_graph_path,
    make_pwn_style_lemma,
)

# How many problems of each property a check keeps to show.
PROBLEMS_SHOWN_PER_PROPERTY = 20


@dataclass(frozen=True, slots=True)
class Problem:
    """One record that breaks one property, in one graph or between graphs."""

    property_name: str
    graph: str
    detail: str


class ProblemList:
    """Counts the problems of each property and keeps the first few of each."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.shown: list[Problem] = []

    def add(self, property_name: str, graph: str, detail: str) -> None:
        """Count one problem, and keep it if it is among the first few.

        Parameters
        ----------
        property_name
            The property broken, such as "graph-3".
        graph
            The graph's path, or the paths of the graphs compared.
        detail
            The record that breaks it and how.
        """
        count = self.counts.get(property_name, 0) + 1
        self.counts[property_name] = count
        if count <= PROBLEMS_SHOWN_PER_PROPERTY:
            self.shown.append(Problem(property_name, graph, detail))

    def extend(self, other: ProblemList) -> None:
        """Add the problems another list counted and kept.

        Parameters
        ----------
        other
            The other list.
        """
        for property_name in sorted(other.counts):
            earlier_count = self.counts.get(property_name, 0)
            self.counts[property_name] = earlier_count + other.counts[property_name]
        for problem in other.shown:
            shown_count = 0
            for kept_problem in self.shown:
                if kept_problem.property_name == problem.property_name:
                    shown_count += 1
            if shown_count < PROBLEMS_SHOWN_PER_PROPERTY:
                self.shown.append(problem)

    def is_empty(self) -> bool:
        """Return True when no property is broken.

        Returns
        -------
        bool
            True when nothing was counted.
        """
        return not self.counts

    def get_sorted_problems(self) -> list[Problem]:
        """Return the problems kept, sorted by property, graph and detail.

        Returns
        -------
        list[Problem]
            At most PROBLEMS_SHOWN_PER_PROPERTY problems of each property.
        """
        return sorted(
            self.shown,
            key=lambda problem: (problem.property_name, problem.graph, problem.detail),
        )


# ------------------------------------------------------------------ one graph


def check_graph(parts: GraphParts) -> ProblemList:
    """Check graph-1 to graph-7 for one graph (6 and 7 only for Wiktionary).

    Parameters
    ----------
    parts
        All five files of the graph.

    Returns
    -------
    ProblemList
        Empty when every property holds.
    """
    problems = ProblemList()
    graph = format_graph_path(parts.graph.graph_id)
    _check_nodes_are_sense_headwords(parts, graph, problems)
    _check_synsets_have_segments(parts, graph, problems)
    _check_mentions_fit_segments(parts, graph, problems)
    _check_mentions_do_not_overlap(parts.mentions, graph, problems)
    _check_edges_follow_the_formula(parts, graph, problems)
    if parts.graph.graph_id.dictionary == "wkt":
        _check_one_sense_per_synset(parts.senses, graph, problems)
        _check_lemmas_are_pwn_style(parts.graph.nodes, graph, problems)
    return problems


def _check_nodes_are_sense_headwords(
    parts: GraphParts, graph: str, problems: ProblemList
) -> None:
    """graph-1: the nodes are exactly the headwords of the senses."""
    sense_nodes = set()
    for sense in parts.senses:
        sense_nodes.add(sense.node)
    _report_difference(problems, "graph-1", graph, sense_nodes, set(parts.graph.nodes))


def _check_synsets_have_segments(
    parts: GraphParts, graph: str, problems: ProblemList
) -> None:
    """graph-2: the synsets of the senses are exactly those of the segments."""
    sense_synsets = set()
    for sense in parts.senses:
        sense_synsets.add(sense.synset)
    segment_synsets = set()
    for segment in parts.segments:
        segment_synsets.add(segment.synset)
    _report_difference(problems, "graph-2", graph, sense_synsets, segment_synsets)


def _check_mentions_fit_segments(
    parts: GraphParts, graph: str, problems: ProblemList
) -> None:
    """graph-3: a mention is in a segment, spells its span, and stands for a node."""
    segment_by_place: dict[tuple[str, int], Segment] = {}
    for segment in parts.segments:
        segment_by_place[(segment.synset, segment.segment_index)] = segment
    nodes = set(parts.graph.nodes)
    for mention in parts.mentions:
        place = (mention.synset, mention.segment_index)
        mention_segment = segment_by_place.get(place)
        if mention_segment is None:
            problems.add("graph-3", graph, f"{mention}: no such segment")
        elif mention_segment.segment[mention.start : mention.end] != mention.surface:
            message = f"{mention}: not the span of {mention_segment}"
            problems.add("graph-3", graph, message)
        if mention.node not in nodes:
            problems.add("graph-3", graph, f"{mention}: the headword is no node")


def _check_mentions_do_not_overlap(
    mentions: tuple[Mention, ...], graph: str, problems: ProblemList
) -> None:
    """graph-4: no two mentions of one segment share a character.

    The mentions are sorted by synset, segment and start, so a mention
    shares a character with an earlier one exactly when it starts before
    the furthest end reached so far in its segment. Comparing it with the
    mention just before it is not enough: in 0-13, 2-5, 6-13 the last
    mention overlaps the first but not the second.
    """
    furthest: Mention | None = None
    for mention in mentions:
        if furthest is not None and not _is_in_same_segment(furthest, mention):
            furthest = None
        if furthest is not None and mention.start < furthest.end:
            problems.add("graph-4", graph, f"{mention} overlaps {furthest}")
        if furthest is None or mention.end > furthest.end:
            furthest = mention


def _is_in_same_segment(mention: Mention, other: Mention) -> bool:
    """Tell whether two mentions are in the same segment."""
    return (mention.synset, mention.segment_index) == (
        other.synset,
        other.segment_index,
    )


def _check_edges_follow_the_formula(
    parts: GraphParts, graph: str, problems: ProblemList
) -> None:
    """graph-5: the edges are those that the formula gives."""
    try:
        formula_edges = find_edges(parts.senses, parts.mentions)
    except ValueError as error:
        problems.add("graph-5", graph, f"the formula cannot be applied: {error}")
        return
    _report_difference(problems, "graph-5", graph, formula_edges, parts.graph.edges)


def _check_one_sense_per_synset(
    senses: tuple[Sense, ...], graph: str, problems: ProblemList
) -> None:
    """graph-6: every synset has exactly one sense, as in a Wiktionary graph."""
    sense_count_by_synset: dict[str, int] = {}
    for sense in senses:
        sense_count = sense_count_by_synset.get(sense.synset, 0)
        sense_count_by_synset[sense.synset] = sense_count + 1
    for synset in sorted(sense_count_by_synset):
        sense_count = sense_count_by_synset[synset]
        if sense_count > 1:
            problems.add("graph-6", graph, f"{synset} has {sense_count} senses")


def _check_lemmas_are_pwn_style(
    nodes: tuple[Node, ...], graph: str, problems: ProblemList
) -> None:
    """graph-7: every lemma is spelled as make_pwn_style_lemma spells it."""
    for node in nodes:
        if make_pwn_style_lemma(node.lemma) != node.lemma:
            problems.add("graph-7", graph, f"{node} is not spelled like a PWN lemma")


def _report_difference(
    problems: ProblemList,
    property_name: str,
    graph: str,
    expected_records: Iterable[object],
    found_records: Iterable[object],
) -> None:
    """Report every record that is expected but not found, or found but not expected."""
    expected_record_set = set(expected_records)
    found_record_set = set(found_records)
    missing_records = expected_record_set - found_record_set
    for record_text in sorted(repr(record) for record in missing_records):
        problems.add(property_name, graph, f"missing: {record_text}")
    unexpected_records = found_record_set - expected_record_set
    for record_text in sorted(repr(record) for record in unexpected_records):
        problems.add(property_name, graph, f"not expected: {record_text}")


# ------------------------------------------------------------------ across graphs
def _name_pair(graph_id: GraphId, against_id: GraphId) -> str:
    """Name two graphs compared, such as "pwn/first/L0 against pwn/all/L0"."""
    return f"{format_graph_path(graph_id)} against {format_graph_path(against_id)}"


def check_l0_and_l1(l0_parts: GraphParts, l1_parts: GraphParts) -> ProblemList:
    """across-1: the L0 and L1 graph have the same nodes, senses and segments.

    Parameters
    ----------
    l0_parts
        The L0 graph of a dictionary and sense selection.
    l1_parts
        The L1 graph of the same dictionary and sense selection.

    Returns
    -------
    ProblemList
        Empty when the property holds.

    Raises
    ------
    ValueError
        If the two graphs are not the L0 and L1 graph of one dictionary
        and sense selection.
    """
    l0_id = l0_parts.graph.graph_id
    l1_id = l1_parts.graph.graph_id
    expected_l1_id = GraphId(l0_id.dictionary, l0_id.sense_selection, "L1")
    graphs = f"{format_graph_path(l0_id)} and {format_graph_path(l1_id)}"
    if l0_id.multi_token_matching != "L0" or l1_id != expected_l1_id:
        message = f"not an L0 and L1 pair: {graphs}"
        raise ValueError(message)
    problems = ProblemList()
    _report_difference(
        problems, "across-1", graphs, l0_parts.graph.nodes, l1_parts.graph.nodes
    )
    _report_difference(problems, "across-1", graphs, l0_parts.senses, l1_parts.senses)
    _report_difference(
        problems, "across-1", graphs, l0_parts.segments, l1_parts.segments
    )
    return problems


def check_selection(all_parts: GraphParts, parts: GraphParts) -> ProblemList:
    """across-2 to across-4: a graph with fewer senses against its all graph.

    Parameters
    ----------
    all_parts
        The `all` graph of a dictionary and multi-token matching.
    parts
        A graph of the same dictionary and multi-token matching with
        another sense selection.

    Returns
    -------
    ProblemList
        Empty when the properties hold.

    Raises
    ------
    ValueError
        If the graphs are not such a pair.
    """
    all_id = all_parts.graph.graph_id
    graph_id = parts.graph.graph_id
    is_same_kind = (all_id.dictionary, all_id.multi_token_matching) == (
        graph_id.dictionary,
        graph_id.multi_token_matching,
    )
    if (
        all_id.sense_selection != "all"
        or graph_id.sense_selection == "all"
        or not is_same_kind
    ):
        message = f"not an all graph and a selection: {_name_pair(graph_id, all_id)}"
        raise ValueError(message)
    problems = ProblemList()
    graphs = _name_pair(graph_id, all_id)
    all_senses = set(all_parts.senses)
    for sense in parts.senses:
        if sense not in all_senses:
            problems.add("across-2", graphs, f"{sense} is not a sense of the all graph")
    selected_segments = select_segments(all_parts.segments, parts.senses)
    _report_difference(problems, "across-3", graphs, selected_segments, parts.segments)
    selected_mentions = select_mentions(all_parts.mentions, parts.senses)
    _report_difference(problems, "across-4", graphs, selected_mentions, parts.mentions)
    return problems


def check_first(pwn_all: GraphParts, pwn_first: GraphParts) -> ProblemList:
    """across-5: pwn/first has the nodes of pwn/all, each with one sense.

    Parameters
    ----------
    pwn_all
        A pwn/all graph.
    pwn_first
        The pwn/first graph with the same multi-token matching.

    Returns
    -------
    ProblemList
        Empty when the property holds.

    Raises
    ------
    ValueError
        If the graphs are not the pwn/all and pwn/first graph of one
        multi-token matching.
    """
    all_id = pwn_all.graph.graph_id
    first_id = pwn_first.graph.graph_id
    is_pair = (
        _has_kind(all_id, "pwn", "all")
        and _has_kind(first_id, "pwn", "first")
        and all_id.multi_token_matching == first_id.multi_token_matching
    )
    if not is_pair:
        message = f"not a pwn/all and pwn/first pair: {_name_pair(first_id, all_id)}"
        raise ValueError(message)
    problems = ProblemList()
    graphs = _name_pair(first_id, all_id)
    _report_difference(
        problems, "across-5", graphs, pwn_all.graph.nodes, pwn_first.graph.nodes
    )
    sense_count_by_node: dict[Node, int] = {}
    for sense in pwn_first.senses:
        sense_count_by_node[sense.node] = sense_count_by_node.get(sense.node, 0) + 1
    for node in pwn_first.graph.nodes:
        if sense_count_by_node.get(node, 0) != 1:
            problems.add(
                "across-5",
                graphs,
                f"{node} has {sense_count_by_node.get(node, 0)} senses",
            )
    return problems


def check_shared(
    pwn_all: GraphParts, pwn_shared: GraphParts, jwn_all: GraphParts
) -> ProblemList:
    """across-6: pwn/shared keeps the senses of pwn/all whose synset is in jwn/all.

    Parameters
    ----------
    pwn_all
        A pwn/all graph.
    pwn_shared
        The pwn/shared graph with the same multi-token matching.
    jwn_all
        A jwn/all graph (its senses are the same in L0 and L1).

    Returns
    -------
    ProblemList
        Empty when the property holds.

    Raises
    ------
    ValueError
        If the graphs are not a pwn/all and pwn/shared graph of one
        multi-token matching and a jwn/all graph.
    """
    all_id = pwn_all.graph.graph_id
    shared_id = pwn_shared.graph.graph_id
    jwn_id = jwn_all.graph.graph_id
    is_pair = (
        _has_kind(all_id, "pwn", "all")
        and _has_kind(shared_id, "pwn", "shared")
        and all_id.multi_token_matching == shared_id.multi_token_matching
    )
    if not is_pair or not _has_kind(jwn_id, "jwn", "all"):
        graphs = f"{_name_pair(shared_id, all_id)}, {format_graph_path(jwn_id)}"
        message = f"not pwn/all, pwn/shared and jwn/all: {graphs}"
        raise ValueError(message)
    jwn_synsets = _collect_synsets(jwn_all.senses)
    expected_senses = []
    for sense in pwn_all.senses:
        if sense.synset in jwn_synsets:
            expected_senses.append(sense)
    problems = ProblemList()
    graphs = _name_pair(shared_id, all_id)
    _report_difference(problems, "across-6", graphs, expected_senses, pwn_shared.senses)
    return problems


def check_jwn_synsets_in_pwn(jwn_all: GraphParts, pwn_all: GraphParts) -> ProblemList:
    """across-7: every synset of jwn/all is a synset of pwn/all.

    Parameters
    ----------
    jwn_all
        A jwn/all graph.
    pwn_all
        A pwn/all graph.

    Returns
    -------
    ProblemList
        Empty when the property holds.

    Raises
    ------
    ValueError
        If the graphs are not a jwn/all and a pwn/all graph.
    """
    jwn_id = jwn_all.graph.graph_id
    pwn_id = pwn_all.graph.graph_id
    if not _has_kind(jwn_id, "jwn", "all") or not _has_kind(pwn_id, "pwn", "all"):
        message = f"not a jwn/all and a pwn/all graph: {_name_pair(jwn_id, pwn_id)}"
        raise ValueError(message)
    pwn_synsets = _collect_synsets(pwn_all.senses)
    problems = ProblemList()
    graphs = _name_pair(jwn_id, pwn_id)
    for synset in sorted(_collect_synsets(jwn_all.senses)):
        if synset not in pwn_synsets:
            problems.add("across-7", graphs, f"{synset} is not a PWN synset")
    return problems


def check_pwn_headwords(
    wkt_all: GraphParts, wkt_selected: GraphParts, pwn_graph: DefinitionGraph
) -> ProblemList:
    """across-8: a Wiktionary selection keeps the wkt/all senses of PWN nodes.

    Parameters
    ----------
    wkt_all
        A wkt/all graph.
    wkt_selected
        The wkt/pwn_all or wkt/pwn_shared graph with the same multi-token
        matching.
    pwn_graph
        The graph whose nodes `wkt_selected` keeps, with the same
        multi-token matching: pwn/all for wkt/pwn_all, pwn/shared for
        wkt/pwn_shared. Only its nodes are used.

    Returns
    -------
    ProblemList
        Empty when the property holds.

    Raises
    ------
    ValueError
        If the graphs are not such a wkt/all graph, Wiktionary selection
        and PWN graph.
    """
    all_id = wkt_all.graph.graph_id
    selected_id = wkt_selected.graph.graph_id
    pwn_id = pwn_graph.graph_id
    pwn_selection = PWN_SELECTION_KEPT_BY.get(selected_id.sense_selection, "")
    is_wiktionary_pair = (
        _has_kind(all_id, "wkt", "all") and selected_id.dictionary == "wkt"
    )
    matchings = {
        all_id.multi_token_matching,
        selected_id.multi_token_matching,
        pwn_id.multi_token_matching,
    }
    graphs = _name_pair(selected_id, pwn_id)
    is_kept_pwn_graph = _has_kind(pwn_id, "pwn", pwn_selection)
    if not is_wiktionary_pair or not is_kept_pwn_graph or len(matchings) != 1:
        message = f"not wkt/all, a Wiktionary selection and its PWN graph: {graphs}"
        raise ValueError(message)
    pwn_nodes = set(pwn_graph.nodes)
    expected_senses = []
    for sense in wkt_all.senses:
        if sense.node in pwn_nodes:
            expected_senses.append(sense)
    problems = ProblemList()
    _report_difference(
        problems, "across-8", graphs, expected_senses, wkt_selected.senses
    )
    return problems


def _has_kind(graph_id: GraphId, dictionary: str, sense_selection: str) -> bool:
    """Tell whether a graph has that dictionary and sense selection."""
    return (graph_id.dictionary, graph_id.sense_selection) == (
        dictionary,
        sense_selection,
    )


def _collect_synsets(senses: tuple[Sense, ...]) -> set[str]:
    """Return the synsets that the senses are in."""
    synsets = set()
    for sense in senses:
        synsets.add(sense.synset)
    return synsets


def check_wordnet_graphs(parts_by_id: dict[GraphId, GraphParts]) -> ProblemList:
    """Check every graph on its own and every relation between the ten WordNet graphs.

    This needs all ten graphs in memory, which suits the sample graphs and
    the tests. A build that cannot hold them all calls the checks above
    one pair at a time instead.

    Parameters
    ----------
    parts_by_id
        All five files of each of the ten graphs.

    Returns
    -------
    ProblemList
        Empty when every graph- and across- property holds.

    Raises
    ------
    ValueError
        If one of the ten graphs is missing.
    """
    missing_ids = _list_missing_graphs(WORDNET_GRAPH_IDS, parts_by_id)
    if missing_ids:
        message = f"missing graph: {format_graph_path(missing_ids[0])}"
        raise ValueError(message)
    problems = ProblemList()
    for graph_id in WORDNET_GRAPH_IDS:
        problems.extend(check_graph(parts_by_id[graph_id]))
    for graph_id in WORDNET_GRAPH_IDS:
        _check_relations_of(graph_id, parts_by_id, problems)
    return problems


def check_wiktionary_graphs(
    parts_by_id: dict[GraphId, GraphParts], pwn_graphs: dict[GraphId, DefinitionGraph]
) -> ProblemList:
    """Check every Wiktionary graph on its own and against the others.

    Parameters
    ----------
    parts_by_id
        All five files of each of the six Wiktionary graphs.
    pwn_graphs
        The nodes and edges of pwn/all and pwn/shared, in L0 and L1
        (read_graph reads them without the large files).

    Returns
    -------
    ProblemList
        Empty when graph-1 to graph-7, across-1 to across-4 and across-8
        hold.

    Raises
    ------
    ValueError
        If one of these graphs is missing.
    """
    pwn_ids = []
    for pwn_selection in PWN_SELECTION_KEPT_BY.values():
        for matching in MULTI_TOKEN_MATCHINGS:
            pwn_ids.append(GraphId("pwn", pwn_selection, matching))
    missing_ids = _list_missing_graphs(WIKTIONARY_GRAPH_IDS, parts_by_id)
    missing_ids.extend(_list_missing_graphs(pwn_ids, pwn_graphs))
    if missing_ids:
        message = f"missing graph: {format_graph_path(missing_ids[0])}"
        raise ValueError(message)
    problems = ProblemList()
    for graph_id in WIKTIONARY_GRAPH_IDS:
        problems.extend(check_graph(parts_by_id[graph_id]))
    for graph_id in WIKTIONARY_GRAPH_IDS:
        _check_relations_of(graph_id, parts_by_id, problems)
        if graph_id.sense_selection in PWN_SELECTION_KEPT_BY:
            _check_kept_pwn_headwords(graph_id, parts_by_id, pwn_graphs, problems)
    return problems


def _list_missing_graphs(
    graph_ids: Iterable[GraphId], available_ids: Container[GraphId]
) -> list[GraphId]:
    """Return the graphs that are not available, in the order given."""
    missing_ids = []
    for graph_id in graph_ids:
        if graph_id not in available_ids:
            missing_ids.append(graph_id)
    return missing_ids


def _check_kept_pwn_headwords(
    graph_id: GraphId,
    parts_by_id: dict[GraphId, GraphParts],
    pwn_graphs: dict[GraphId, DefinitionGraph],
    problems: ProblemList,
) -> None:
    """Run across-8 for wkt/pwn_all or wkt/pwn_shared."""
    matching = graph_id.multi_token_matching
    pwn_selection = PWN_SELECTION_KEPT_BY[graph_id.sense_selection]
    wkt_all = parts_by_id[GraphId("wkt", "all", matching)]
    pwn_graph = pwn_graphs[GraphId("pwn", pwn_selection, matching)]
    problems.extend(check_pwn_headwords(wkt_all, parts_by_id[graph_id], pwn_graph))


def _check_relations_of(
    graph_id: GraphId, parts_by_id: dict[GraphId, GraphParts], problems: ProblemList
) -> None:
    """Run the across- checks in which `graph_id` is the second graph."""
    parts = parts_by_id[graph_id]
    matching = graph_id.multi_token_matching
    if matching == "L1":
        l0_id = GraphId(graph_id.dictionary, graph_id.sense_selection, "L0")
        problems.extend(check_l0_and_l1(parts_by_id[l0_id], parts))
    all_parts = parts_by_id[GraphId(graph_id.dictionary, "all", matching)]
    if graph_id.sense_selection != "all":
        problems.extend(check_selection(all_parts, parts))
    if graph_id.sense_selection == "first":
        problems.extend(check_first(all_parts, parts))
    if graph_id.sense_selection == "shared":
        jwn_all = parts_by_id[GraphId("jwn", "all", matching)]
        problems.extend(check_shared(all_parts, parts, jwn_all))
    if graph_id.dictionary == "jwn" and graph_id.sense_selection == "all":
        pwn_all = parts_by_id[GraphId("pwn", "all", matching)]
        problems.extend(check_jwn_synsets_in_pwn(parts, pwn_all))
