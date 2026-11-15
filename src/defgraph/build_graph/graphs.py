"""Put together one graph and count what the preprocessing did for it.

A graph is made from its senses, the segments of its synsets and the
`all` graph's mentions that fall in those segments and stand for its
nodes (docs/graph_format.md §1). Its counts are taken over its own
segments, and those of mentions over its own mentions
(docs/preprocessing.md §7).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from defgraph.build_graph.events import (
    FALLBACK_NAMES,
    MENTION_NAMES,
    UNMATCHED_NAMES,
    Event,
    count_event_details,
    count_events,
    list_event_names,
)
from defgraph.build_graph.selection import list_nodes
from defgraph.graph.rules import find_edges, select_mentions, select_segments
from defgraph.graph.types import (
    DefinitionGraph,
    GraphId,
    GraphParts,
    Mention,
    Segment,
    Sense,
)

DROPPED_MENTIONS = "mentions dropped: headword not a node"


def make_graph_parts(
    graph_id: GraphId,
    senses: tuple[Sense, ...],
    segments: Iterable[Segment],
    all_mentions: Iterable[Mention],
) -> GraphParts:
    """Make the five files of one graph.

    Parameters
    ----------
    graph_id
        The graph.
    senses
        Its senses, sorted by part of speech, lemma and synset.
    segments
        Every segment of the dictionary, sorted by synset and number.
    all_mentions
        The mentions of the dictionary's `all` graph with the same
        multi-token matching, sorted by synset, segment number and start.

    Returns
    -------
    GraphParts
        Its nodes, edges, senses, segments and mentions.
    """
    kept_segments = select_segments(segments, senses)
    kept_mentions = select_mentions(all_mentions, senses)
    edges = find_edges(senses, kept_mentions)
    graph = DefinitionGraph(graph_id, list_nodes(senses), edges)
    return GraphParts(graph, senses, kept_segments, kept_mentions)


def list_segment_keys(segments: Iterable[Segment]) -> set[tuple[str, int]]:
    """Collect the (synset, segment number) pairs of some segments.

    Parameters
    ----------
    segments
        Segments.

    Returns
    -------
    set[tuple[str, int]]
        Their pairs.
    """
    segment_keys = set()
    for segment in segments:
        segment_keys.add((segment.synset, segment.segment_index))
    return segment_keys


def count_dropped_mentions(all_mentions: Iterable[Mention], parts: GraphParts) -> int:
    """Count the `all` graph's mentions in a graph's segments that it drops.

    Parameters
    ----------
    all_mentions
        The mentions of the `all` graph with the same multi-token matching.
    parts
        A graph of another sense selection.

    Returns
    -------
    int
        How many of those mentions fall in the graph's segments but stand
        for a headword that is not one of its nodes.
    """
    segment_keys = list_segment_keys(parts.segments)
    in_segments_count = 0
    for mention in all_mentions:
        if (mention.synset, mention.segment_index) in segment_keys:
            in_segments_count += 1
    return in_segments_count - len(parts.mentions)


@dataclass(frozen=True, slots=True)
class GraphCounts:
    """What the preprocessing did for one graph, over its own segments.

    `counts` maps an event name to its count. `fallbacks` and `unmatched`
    map (event name, form, lemma, pos) to a count, for the fallback and
    unmatched events (see events.Event for what form, lemma and pos hold).
    """

    counts: Counter[str]
    fallbacks: Counter[tuple[str, str, str, str]]
    unmatched: Counter[tuple[str, str, str, str]]


def select_graph_events(events: Iterable[Event], parts: GraphParts) -> list[Event]:
    """Keep the events that belong to one graph.

    Parameters
    ----------
    events
        The events of every segment of the graph's dictionary.
    parts
        The graph.

    Returns
    -------
    list[Event]
        The events of the graph's segments, in the order given. The event of
        a mention or a fallback is kept only when its headword is a node of
        the graph, so that these counts describe the graph's own mentions;
        the others are counted as DROPPED_MENTIONS.
    """
    segment_keys = list_segment_keys(parts.segments)
    node_keys = set()
    for node in parts.graph.nodes:
        node_keys.add((node.lemma, node.pos))
    graph_events = []
    for event in events:
        if (event.synset, event.segment_index) not in segment_keys:
            continue
        is_mention_event = event.name in MENTION_NAMES or event.name in FALLBACK_NAMES
        if is_mention_event and (event.lemma, event.pos) not in node_keys:
            continue
        graph_events.append(event)
    return graph_events


def count_graph(
    parts: GraphParts, events: Iterable[Event], all_mentions: Iterable[Mention]
) -> GraphCounts:
    """Count the events of a graph.

    Parameters
    ----------
    parts
        The graph.
    events
        The events of every segment of its dictionary: of making the
        segments, of the analysis and of the matching with its multi-token
        matching.
    all_mentions
        The mentions of the `all` graph with the same multi-token matching.

    Returns
    -------
    GraphCounts
        The counts of the events select_graph_events keeps. `counts` holds
        every name of list_event_names, 0 when no event has it, and for a
        sense selection other than `all` also DROPPED_MENTIONS.

    Raises
    ------
    ValueError
        If an event has a name that list_event_names does not hold.
    """
    graph_id = parts.graph.graph_id
    graph_events = select_graph_events(events, parts)
    segment_keys = list_segment_keys(parts.segments)
    counts: Counter[str] = Counter(
        dict.fromkeys(list_event_names(graph_id.dictionary), 0)
    )
    found_counts = count_events(graph_events, segment_keys)
    for name in sorted(found_counts):
        if name not in counts:
            message = f"an event name that no list holds: {name!r}"
            raise ValueError(message)
        counts[name] = found_counts[name]
    if graph_id.sense_selection != "all":
        counts[DROPPED_MENTIONS] = count_dropped_mentions(all_mentions, parts)
    fallbacks = count_event_details(graph_events, segment_keys, set(FALLBACK_NAMES))
    unmatched = count_event_details(graph_events, segment_keys, set(UNMATCHED_NAMES))
    return GraphCounts(counts, fallbacks, unmatched)
