"""The languages, the two directions and the analyses of a comparison.

Nothing here reads or writes a file (docs/comparison.md §1, §2).
A comparison pairs two graphs: a PWN graph with a JWN graph (the main
comparison), two English graphs, or wkt/pwn_shared/L1 with the JWN graph
(wiktionary_jwn); all of them run the same analyses. It is read in both
directions. In each
direction the candidates are the cycle nodes of the source graph (every
other node has grounding share 0), and an analysis keeps those with at
least one translation:

- main_cells: shuffle cells of part of speech, sense count and translation
  count;
- degrees_held: in-degree and out-degree held as well;
- core_only: the cycle nodes of the source Core, with translations counted
  only among the nodes of the target Core, and cells rebuilt over them;
- pos_only: shuffle cells of part of speech alone;
- no_cells: one shuffle cell that holds every kept node.

The last two, with main_cells in three bands and degrees_held in five
(CELL_RULE_ANALYSES), show how far the preservation index depends on the
cells.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from defgraph.comparison.analysis import (
    MonteCarloErrors,
    OverlapMeasures,
    SourceShares,
    TargetNone,
    find_grounding_shares,
    find_monte_carlo_errors,
    find_point_shares,
    measure_overlap,
)
from defgraph.comparison.cells import (
    find_cell_keys,
    find_within_cell_rank_correlation,
    group_cells,
)
from defgraph.comparison.resampling import find_unit_mean, pool_units
from defgraph.comparison.translation_shares import (
    ExactComponent,
    find_core_none_batches,
    find_core_share_batches,
    find_exact_components,
    find_exact_none,
    find_exact_shares,
)
from defgraph.comparison.translations import (
    count_senses,
    find_same_headwords,
    find_translations,
    is_same_language,
    lend_pwn_senses,
)
from defgraph.graph.types import (
    DefinitionGraph,
    GraphId,
    Node,
    Sense,
    format_graph_path,
    get_node_sort_key,
)
from defgraph.grounding.covered_edges import find_components_without_covered_edges
from defgraph.kernel.components import choose_core, find_components

MAIN_COMPARISON = "main_comparison"
# The English comparisons, of two English graphs; each one's
# kind of translation is in TRANSLATION_KINDS below.
WIKTIONARY_SHARED = "wiktionary_shared"
SENSE_RANGE = "sense_range"
# sense_range again, with translations that share a synset as between the
# languages, to show how much the rule of translation moves the index.
SENSE_RANGE_SYNSETS = "sense_range_synsets"
# The main comparison with Wiktionary's graph in place of PWN's: how far
# the agreement between the languages depends on the English dictionary.
WIKTIONARY_JWN = "wiktionary_jwn"
# wiktionary_shared again, with the synsets of the same PWN headword as in
# wiktionary_jwn, so that PWN's two other graphs are compared by one rule.
WIKTIONARY_SHARED_SYNSETS = "wiktionary_shared_synsets"
# The two graphs of each comparison: for the first, the PWN graph and the
# JWN graph (docs/comparison.md §1).
COMPARISON_GRAPHS = {
    MAIN_COMPARISON: (GraphId("pwn", "shared", "L1"), GraphId("jwn", "all", "L1")),
    WIKTIONARY_SHARED: (
        GraphId("pwn", "shared", "L1"),
        GraphId("wkt", "pwn_shared", "L1"),
    ),
    SENSE_RANGE: (GraphId("pwn", "shared", "L1"), GraphId("pwn", "all", "L1")),
    SENSE_RANGE_SYNSETS: (
        GraphId("pwn", "shared", "L1"),
        GraphId("pwn", "all", "L1"),
    ),
    WIKTIONARY_JWN: (GraphId("wkt", "pwn_shared", "L1"), GraphId("jwn", "all", "L1")),
    WIKTIONARY_SHARED_SYNSETS: (
        GraphId("pwn", "shared", "L1"),
        GraphId("wkt", "pwn_shared", "L1"),
    ),
}
# The names of each comparison's two directions: from its first graph to
# its second, then back.
DIRECTION_NAMES = {
    MAIN_COMPARISON: ("pwn_to_jwn", "jwn_to_pwn"),
    WIKTIONARY_SHARED: ("pwn_to_wkt", "wkt_to_pwn"),
    SENSE_RANGE: ("shared_to_all", "all_to_shared"),
    SENSE_RANGE_SYNSETS: ("shared_to_all", "all_to_shared"),
    WIKTIONARY_JWN: ("wkt_to_jwn", "jwn_to_wkt"),
    WIKTIONARY_SHARED_SYNSETS: ("pwn_to_wkt", "wkt_to_pwn"),
}
# How each comparison finds a node's translations: the headwords of the
# other graph that share a synset with it, the same headword, or the
# headwords that share a synset with the PWN senses of the same headword
# (translations.lend_pwn_senses).
SYNSET_TRANSLATION = "synset"
SAME_HEADWORD_TRANSLATION = "same_headword"
PWN_HEADWORD_TRANSLATION = "pwn_headword"
TRANSLATION_KINDS = {
    MAIN_COMPARISON: SYNSET_TRANSLATION,
    WIKTIONARY_SHARED: SAME_HEADWORD_TRANSLATION,
    SENSE_RANGE: SAME_HEADWORD_TRANSLATION,
    SENSE_RANGE_SYNSETS: SYNSET_TRANSLATION,
    WIKTIONARY_JWN: PWN_HEADWORD_TRANSLATION,
    WIKTIONARY_SHARED_SYNSETS: PWN_HEADWORD_TRANSLATION,
}
# The PWN graph whose senses a Wiktionary node takes, for the comparisons
# that translate through PWN headwords: pwn/shared/L1, since wkt/pwn_shared
# keeps the Wiktionary senses of its nodes, and the main comparison pairs
# it with the same JWN graph.
PWN_SENSE_GRAPHS = {
    WIKTIONARY_JWN: GraphId("pwn", "shared", "L1"),
    WIKTIONARY_SHARED_SYNSETS: GraphId("pwn", "shared", "L1"),
}
# The graphs PWN headwords translate between: wkt/pwn_shared/L1, whose
# nodes are headwords of pwn/shared/L1 and take its senses, and the graphs
# it is compared with that way (itself in its self comparison). Another
# Wiktionary graph or PWN graph would take senses of a graph it was not
# made from.
PWN_HEADWORD_GRAPHS = frozenset(
    {
        GraphId("wkt", "pwn_shared", "L1"),
        GraphId("pwn", "shared", "L1"),
        GraphId("jwn", "all", "L1"),
    }
)
ANALYSIS_KINDS = ("main_cells", "degrees_held", "core_only", "pos_only", "no_cells")
# The analyses that change only the cells of the main analysis: fewer
# bands, the degrees in as many bands as the counts, part of speech alone,
# and no cells at all. pos_only and no_cells cut no value into bands, so
# their number of bands is written as 1.
CELL_RULE_ANALYSES = (
    ("main_cells", 3),
    ("degrees_held", 5),
    ("pos_only", 1),
    ("no_cells", 1),
)
# The one part of speech that no_cells gives every node, so that all of
# them share one cell.
NO_CELLS_LABEL = "all"
# Nodes in cells of at most this many nodes are counted in the output: a
# shuffle can reorder such a cell in at most 3! = 6 ways, so the cell adds
# little to the spread of chance.
SMALL_CELL_SIZE = 3


@dataclass(frozen=True, slots=True)
class CoreSnapshots:
    """The Core snapshots of one graph and grounding share, as saved.

    packed_runs holds one array of numpy.packbits rows per run, in run
    order. Each run is cut into batches_per_run batches. is_pooled is True
    for random-order draws, whose batches form one resampling unit.
    """

    packed_runs: list[npt.NDArray[np.uint8]]
    batches_per_run: int
    is_pooled: bool


@dataclass(frozen=True, slots=True)
class Language:
    """What a comparison needs of one graph and one grounding share.

    cycle_nodes are in the order of nodes.tsv. core_numbers maps each node
    of the Core to its number (index_graph's). core_units holds, per
    resampling unit, the grounding share of every Core node in each batch.
    exact_shares holds the exact grounding share of every node of the other
    components with a cycle.
    """

    graph: DefinitionGraph
    senses: tuple[Sense, ...]
    cycle_nodes: tuple[Node, ...]
    core_numbers: dict[Node, int]
    exact_components: list[ExactComponent]
    exact_shares: dict[Node, Fraction]
    snapshots: CoreSnapshots
    core_units: list[npt.NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class Direction:
    """One direction of a comparison, for all of the source's cycle nodes.

    translations[i] holds the translations of source.cycle_nodes[i];
    core_none_units holds, per resampling unit of the target, the share of
    each batch's sets of the target Core that hold none of them (one column
    per cycle node); exact_none[i] is the probability that no other
    component of the target holds one.
    """

    name: str
    source: Language
    target: Language
    translations: tuple[tuple[Node, ...], ...]
    core_none_units: list[npt.NDArray[np.float64]]
    exact_none: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RunCounts:
    """How many shuffles and resamples each analysis draws."""

    shuffle_count: int
    resample_count: int


@dataclass(frozen=True, slots=True)
class AnalysisRow:
    """Every number of one analysis, as written to the output.

    cycle_node_count counts the cycle nodes the analysis starts from (for
    core_only, those of the source Core), and source_node_count those it
    keeps (with a translation, or for core_only one in the target Core);
    cells are described by their number, their median size and the number
    of nodes in cells of at most SMALL_CELL_SIZE nodes. A rank correlation
    is None when it is not defined.
    """

    direction: str
    analysis: str
    band_count: int
    cycle_node_count: int
    source_node_count: int
    cell_count: int
    median_cell_size: float
    small_cell_node_count: int
    coverage_share: float
    measures: OverlapMeasures
    errors: MonteCarloErrors
    rank_correlation_in_degree: float | None
    rank_correlation_out_degree: float | None


def find_direction_graphs(
    comparison: str, direction_name: str
) -> tuple[GraphId, GraphId]:
    """Return the source graph and the target graph of one direction of a comparison.

    Parameters
    ----------
    comparison
        One of COMPARISON_GRAPHS.
    direction_name
        One of the comparison's DIRECTION_NAMES.

    Returns
    -------
    tuple[GraphId, GraphId]
        The source graph, then the target graph.

    Raises
    ------
    ValueError
        If the comparison or the direction is unknown.
    """
    if comparison not in COMPARISON_GRAPHS:
        message = f"unknown comparison: {comparison!r}"
        raise ValueError(message)
    first_graph, second_graph = COMPARISON_GRAPHS[comparison]
    first_name, second_name = DIRECTION_NAMES[comparison]
    if direction_name == first_name:
        return first_graph, second_graph
    if direction_name == second_name:
        return second_graph, first_graph
    message = f"{comparison} has no direction {direction_name!r}"
    raise ValueError(message)


def list_analyses(comparison: str, share_name: str) -> list[tuple[str, int]]:
    """Return the analyses of one comparison and grounding share.

    Every comparison runs the same ones.

    Parameters
    ----------
    comparison
        One of COMPARISON_GRAPHS.
    share_name
        penalty_8, penalty_16 or random_order.

    Returns
    -------
    list[tuple[str, int]]
        (analysis kind, number of bands), in the order to run them.

    Raises
    ------
    ValueError
        If the comparison is not one of COMPARISON_GRAPHS.
    """
    if comparison not in COMPARISON_GRAPHS:
        message = f"unknown comparison: {comparison!r}"
        raise ValueError(message)
    if share_name == "random_order":
        return [("main_cells", 5)]
    return [
        ("main_cells", 5),
        ("main_cells", 10),
        ("degrees_held", 3),
        ("core_only", 5),
    ]


def make_language(
    graph: DefinitionGraph,
    senses: tuple[Sense, ...],
    size_penalty: int | None,
    snapshots: CoreSnapshots,
) -> Language:
    """Gather what a comparison needs of one graph and one grounding share.

    Parameters
    ----------
    graph
        The definition graph; an edge goes from a node to a node it is used
        to define.
    senses
        The graph's senses.
    size_penalty
        The size penalty, or None for the random-order share.
    snapshots
        The Core snapshots of the grounding share.

    Returns
    -------
    Language
        The graph's cycle nodes, Core numbers, exact components and the
        batches of its Core.

    Raises
    ------
    ValueError
        If a cycle node lies neither in the Core nor in another component
        with a cycle.
    """
    components = find_components(graph)
    core = choose_core(components)
    core_numbers = {}
    for number, node in enumerate(core.nodes):
        core_numbers[node] = number
    exact_components = find_exact_components(components[1:], size_penalty)
    exact_shares = find_exact_shares(exact_components)
    cycle_nodes = list_cycle_nodes(graph)
    for node in cycle_nodes:
        if node not in core_numbers and node not in exact_shares:
            message = f"cycle node {node} lies in no component with a cycle"
            raise ValueError(message)
    batches = find_core_share_batches(
        snapshots.packed_runs, len(core.nodes), snapshots.batches_per_run
    )
    core_units = pool_units(batches) if snapshots.is_pooled else batches
    return Language(
        graph=graph,
        senses=senses,
        cycle_nodes=cycle_nodes,
        core_numbers=core_numbers,
        exact_components=exact_components,
        exact_shares=exact_shares,
        snapshots=snapshots,
        core_units=core_units,
    )


def list_cycle_nodes(graph: DefinitionGraph) -> tuple[Node, ...]:
    """Return the cycle nodes of a graph, in the order of nodes.tsv.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    tuple[Node, ...]
        The nodes that still lie on a cycle once the covered edges are
        removed.
    """
    cycle_nodes: set[Node] = set()
    for component in find_components_without_covered_edges(graph):
        cycle_nodes.update(component.nodes)
    return tuple(sorted(cycle_nodes, key=get_node_sort_key))


def make_direction(
    name: str,
    source: Language,
    target: Language,
    translation_kind: str,
    pwn_senses: tuple[Sense, ...] = (),
) -> Direction:
    """Find the translations and the target's part of each translation share.

    A translation shares a synset with the node (SYNSET_TRANSLATION), is
    the same headword (SAME_HEADWORD_TRANSLATION), or shares a synset with
    the node once every Wiktionary side has taken the PWN senses of the same
    headword (PWN_HEADWORD_TRANSLATION), as the comparison says. The source
    and the target may be the same language: that is a self comparison.

    Parameters
    ----------
    name
        The direction's name, such as "pwn_to_jwn".
    source
        The language whose grounding shares are compared.
    target
        The language whose grounding sets the translations are looked for in.
    translation_kind
        SYNSET_TRANSLATION, SAME_HEADWORD_TRANSLATION or
        PWN_HEADWORD_TRANSLATION (TRANSLATION_KINDS gives each comparison's).
    pwn_senses
        For PWN_HEADWORD_TRANSLATION, the senses of the comparison's graph
        in PWN_SENSE_GRAPHS; unused otherwise.

    Returns
    -------
    Direction
        For every cycle node of the source, its translations, the batch
        shares of target Core sets that hold none of them, and the exact
        probability that no other target component holds one.
    """
    all_translations = find_kind_of_translations(
        source, target, translation_kind, pwn_senses
    )
    translations = []
    core_numbers = []
    for node in source.cycle_nodes:
        node_translations = all_translations.get(node, ())
        translations.append(node_translations)
        core_numbers.append(_list_core_numbers(node_translations, target))
    batches = find_core_none_batches(
        target.snapshots.packed_runs,
        len(target.core_numbers),
        core_numbers,
        target.snapshots.batches_per_run,
    )
    core_none_units = pool_units(batches) if target.snapshots.is_pooled else batches
    exact_none = []
    for probability in find_exact_none(target.exact_components, translations):
        exact_none.append(float(probability))
    return Direction(
        name=name,
        source=source,
        target=target,
        translations=tuple(translations),
        core_none_units=core_none_units,
        exact_none=np.array(exact_none, dtype=np.float64),
    )


def find_kind_of_translations(
    source: Language,
    target: Language,
    translation_kind: str,
    pwn_senses: tuple[Sense, ...] = (),
) -> dict[Node, tuple[Node, ...]]:
    """Find the translations of every source node by the given rule.

    Parameters
    ----------
    source
        The language whose nodes are translated.
    target
        The language the translations are nodes of.
    translation_kind
        SYNSET_TRANSLATION, SAME_HEADWORD_TRANSLATION or
        PWN_HEADWORD_TRANSLATION.
    pwn_senses
        For PWN_HEADWORD_TRANSLATION, the senses of a PWN graph.

    Returns
    -------
    dict[Node, tuple[Node, ...]]
        As find_translations or find_same_headwords gives them. By PWN
        headwords, a Wiktionary source node that is no PWN node has no key.

    Raises
    ------
    ValueError
        If the kind is unknown, the same headword is asked between two
        languages, synsets are asked of a Wiktionary graph, whose synsets
        number senses (docs/graph_format.md §1), or PWN headwords are asked
        without PWN senses, of two graphs neither of which is Wiktionary's,
        or of a graph outside PWN_HEADWORD_GRAPHS.
    """
    source_id, target_id = source.graph.graph_id, target.graph.graph_id
    graphs = f"{format_graph_path(source_id)} and {format_graph_path(target_id)}"
    dictionaries = {source_id.dictionary, target_id.dictionary}
    if translation_kind == SAME_HEADWORD_TRANSLATION:
        if not is_same_language(source_id, target_id):
            message = f"the same headword between two languages: {graphs}"
            raise ValueError(message)
        return find_same_headwords(source.senses, target.senses)
    if translation_kind == SYNSET_TRANSLATION:
        if "wkt" in dictionaries:
            message = f"Wiktionary synsets match no other synset: {graphs}"
            raise ValueError(message)
        return find_translations(source.senses, target.senses)
    if translation_kind == PWN_HEADWORD_TRANSLATION:
        if "wkt" not in dictionaries:
            message = f"PWN headwords are lent only to Wiktionary: {graphs}"
            raise ValueError(message)
        if not {source_id, target_id} <= PWN_HEADWORD_GRAPHS:
            message = f"PWN headwords do not translate between {graphs}"
            raise ValueError(message)
        if not pwn_senses:
            message = f"PWN headwords need the senses of a PWN graph: {graphs}"
            raise ValueError(message)
        source_senses = _lend_if_wiktionary(source, pwn_senses)
        target_senses = _lend_if_wiktionary(target, pwn_senses)
        return find_translations(source_senses, target_senses)
    message = f"unknown kind of translation: {translation_kind!r}"
    raise ValueError(message)


def _lend_if_wiktionary(
    language: Language, pwn_senses: tuple[Sense, ...]
) -> tuple[Sense, ...]:
    """Return the PWN senses lent to a Wiktionary graph, or another graph's own."""
    if language.graph.graph_id.dictionary == "wkt":
        return lend_pwn_senses(language.senses, pwn_senses)
    return language.senses


def _list_core_numbers(translations: Sequence[Node], target: Language) -> list[int]:
    """Return the target Core numbers of the translations that lie in the Core."""
    numbers = []
    for translation in translations:
        if translation in target.core_numbers:
            numbers.append(target.core_numbers[translation])
    return numbers


def count_degrees(graph: DefinitionGraph) -> tuple[dict[Node, int], dict[Node, int]]:
    """Count the edges into and out of every node of a graph.

    Parameters
    ----------
    graph
        A definition graph.

    Returns
    -------
    tuple[dict[Node, int], dict[Node, int]]
        The in-degree and the out-degree of every node.
    """
    in_degrees = dict.fromkeys(graph.nodes, 0)
    out_degrees = dict.fromkeys(graph.nodes, 0)
    for edge in graph.edges:
        out_degrees[edge.source] += 1
        in_degrees[edge.target] += 1
    return in_degrees, out_degrees


def select_positions(direction: Direction, kind: str) -> tuple[list[int], list[int]]:
    """Return the candidates of an analysis and those it keeps, as positions.

    Parameters
    ----------
    direction
        The direction.
    kind
        One of ANALYSIS_KINDS.

    Returns
    -------
    tuple[list[int], list[int]]
        The positions in source.cycle_nodes of the candidates (all cycle
        nodes, or for core_only those of the source Core) and of the ones
        kept (with a translation, or for core_only with one in the target
        Core).

    Raises
    ------
    ValueError
        If kind is not one of ANALYSIS_KINDS.
    """
    if kind not in ANALYSIS_KINDS:
        message = f"unknown analysis: {kind!r}"
        raise ValueError(message)
    candidates = []
    kept = []
    for position, node in enumerate(direction.source.cycle_nodes):
        translations = direction.translations[position]
        if kind == "core_only":
            if node not in direction.source.core_numbers:
                continue
            translations = _list_core_translations(translations, direction.target)
        candidates.append(position)
        if translations:
            kept.append(position)
    return candidates, kept


def _list_core_translations(
    translations: Sequence[Node], target: Language
) -> tuple[Node, ...]:
    """Return the translations that lie in the target Core."""
    core_translations = []
    for translation in translations:
        if translation in target.core_numbers:
            core_translations.append(translation)
    return tuple(core_translations)


def make_held_values(
    direction: Direction, kind: str, positions: Sequence[int]
) -> list[list[int]]:
    """Return the values an analysis holds fixed, for the kept source nodes.

    Parameters
    ----------
    direction
        The direction.
    kind
        One of ANALYSIS_KINDS.
    positions
        The kept nodes' positions in source.cycle_nodes.

    Returns
    -------
    list[list[int]]
        Sense count and translation count (counted in the target Core for
        core_only), then for degrees_held the in-degree and the out-degree
        in the source graph; each with one item per kept node. No value for
        pos_only and no_cells.
    """
    if kind in ("pos_only", "no_cells"):
        return []
    in_degrees, out_degrees = count_degrees(direction.source.graph)
    sense_counts = count_senses(direction.source.senses)
    held: list[list[int]] = [[], [], [], []]
    for position in positions:
        node = direction.source.cycle_nodes[position]
        translations = direction.translations[position]
        if kind == "core_only":
            translations = _list_core_translations(translations, direction.target)
        held[0].append(sense_counts[node])
        held[1].append(len(translations))
        held[2].append(in_degrees[node])
        held[3].append(out_degrees[node])
    if kind == "degrees_held":
        return held
    return held[:2]


def make_source_shares(direction: Direction, positions: Sequence[int]) -> SourceShares:
    """Say where the grounding share of each kept source node comes from.

    Parameters
    ----------
    direction
        The direction.
    positions
        The nodes' positions in source.cycle_nodes.

    Returns
    -------
    SourceShares
        Their Core numbers (or -1) and exact shares, with the source Core's
        resampling units.
    """
    core_columns = []
    exact_shares = []
    for position in positions:
        node = direction.source.cycle_nodes[position]
        if node in direction.source.core_numbers:
            core_columns.append(direction.source.core_numbers[node])
            exact_shares.append(0.0)
        else:
            core_columns.append(-1)
            exact_shares.append(float(direction.source.exact_shares[node]))
    return SourceShares(
        core_columns=np.array(core_columns, dtype=np.int64),
        exact_shares=np.array(exact_shares, dtype=np.float64),
        core_units=direction.source.core_units,
    )


def make_target_none(
    direction: Direction, kind: str, positions: Sequence[int]
) -> TargetNone:
    """Say where the translation share of each kept source node comes from.

    Parameters
    ----------
    direction
        The direction.
    kind
        One of ANALYSIS_KINDS; core_only ignores the components outside the
        target Core.
    positions
        The nodes' positions in source.cycle_nodes.

    Returns
    -------
    TargetNone
        The columns of the target Core's batches for these nodes, and their
        exact parts (1 for core_only).
    """
    core_units = []
    for batches in direction.core_none_units:
        core_units.append(batches[:, list(positions)])
    exact_none = direction.exact_none[list(positions)]
    if kind == "core_only":
        exact_none = np.ones(len(positions), dtype=np.float64)
    return TargetNone(core_units=core_units, exact_none=exact_none)


def find_coverage_share(
    direction: Direction, candidates: Sequence[int], kept: Sequence[int]
) -> float:
    """Return the share of the candidates' grounding shares held by the kept nodes.

    Parameters
    ----------
    direction
        The direction.
    candidates
        The positions of the candidates.
    kept
        The positions of the nodes kept.

    Returns
    -------
    float
        The sum of the kept nodes' grounding shares divided by that of the
        candidates', from all batches.

    Raises
    ------
    ValueError
        If the candidates' grounding shares add up to 0.
    """
    source = make_source_shares(direction, candidates)
    grounding_shares = find_grounding_shares(source, find_unit_mean(source.core_units))
    shares_by_position = {}
    for position, share in zip(candidates, grounding_shares.tolist(), strict=True):
        shares_by_position[position] = share
    kept_total = 0.0
    for position in kept:
        kept_total += shares_by_position[position]
    candidate_total = float(grounding_shares.sum())
    if candidate_total <= 0:
        message = "the candidates' grounding shares add up to 0"
        raise ValueError(message)
    return kept_total / candidate_total


def describe_cells(cells: Sequence[Sequence[int]]) -> tuple[int, float, int]:
    """Return the number of cells, their median size and the nodes in small cells.

    Parameters
    ----------
    cells
        The positions of the nodes of each cell.

    Returns
    -------
    tuple[int, float, int]
        The number of cells, the median number of nodes per cell, and the
        number of nodes in cells of at most SMALL_CELL_SIZE nodes.
    """
    sizes = []
    small_cell_node_count = 0
    for positions in cells:
        sizes.append(len(positions))
        if len(positions) <= SMALL_CELL_SIZE:
            small_cell_node_count += len(positions)
    return len(cells), float(statistics.median(sizes)), small_cell_node_count


@dataclass(frozen=True, slots=True)
class PreparedAnalysis:
    """The nodes, cells and inputs of one analysis, before any measure.

    candidates and kept are positions in source.cycle_nodes; cells hold
    positions in kept, and cell_keys[i] names cells[i] by its part of
    speech and its band of each held value; source and target follow the
    order of kept.
    """

    candidates: list[int]
    kept: list[int]
    cells: list[list[int]]
    cell_keys: list[tuple[str | int, ...]]
    source: SourceShares
    target: TargetNone


def prepare_analysis(
    direction: Direction,
    kind: str,
    band_count: int,
    allowed_nodes: frozenset[Node] | None = None,
) -> PreparedAnalysis:
    """Choose an analysis's nodes, build its cells and say where its shares come from.

    Parameters
    ----------
    direction
        The direction.
    kind
        One of ANALYSIS_KINDS.
    band_count
        The number of bands of every held value.
    allowed_nodes
        When given, only these source nodes are kept, and the bands and
        cells are made among them, as an analysis makes them among its own
        nodes. None keeps every node the analysis keeps.

    Returns
    -------
    PreparedAnalysis
        The candidates, the kept nodes, their shuffle cells and the inputs
        of their grounding and translation shares.
    """
    candidates, kept = select_positions(direction, kind)
    if allowed_nodes is not None:
        kept = _keep_allowed(direction, kept, allowed_nodes)
    held_values = make_held_values(direction, kind, kept)
    parts_of_speech: list[str] = []
    for position in kept:
        parts_of_speech.append(direction.source.cycle_nodes[position].pos)
    if kind == "no_cells":
        parts_of_speech = [NO_CELLS_LABEL] * len(kept)
    node_keys = find_cell_keys(parts_of_speech, held_values, band_count)
    cells = group_cells(node_keys)
    cell_keys = []
    for positions in cells:
        cell_keys.append(node_keys[positions[0]])
    return PreparedAnalysis(
        candidates=candidates,
        kept=kept,
        cells=cells,
        cell_keys=cell_keys,
        source=make_source_shares(direction, kept),
        target=make_target_none(direction, kind, kept),
    )


def _keep_allowed(
    direction: Direction, kept: Sequence[int], allowed_nodes: frozenset[Node]
) -> list[int]:
    """Return the kept positions whose source node is allowed."""
    allowed_positions = []
    for position in kept:
        if direction.source.cycle_nodes[position] in allowed_nodes:
            allowed_positions.append(position)
    return allowed_positions


def find_rank_correlations(
    direction: Direction,
    prepared: PreparedAnalysis,
    grounding_shares: npt.NDArray[np.float64],
) -> tuple[float | None, float | None]:
    """Return the within-cell rank correlation of the grounding share with each degree.

    Parameters
    ----------
    direction
        The direction.
    prepared
        The analysis.
    grounding_shares
        The grounding share of each kept node.

    Returns
    -------
    tuple[float | None, float | None]
        The correlation with the in-degree and with the out-degree in the
        source graph, None when not defined.
    """
    in_degrees, out_degrees = count_degrees(direction.source.graph)
    node_in_degrees = []
    node_out_degrees = []
    for position in prepared.kept:
        node = direction.source.cycle_nodes[position]
        node_in_degrees.append(float(in_degrees[node]))
        node_out_degrees.append(float(out_degrees[node]))
    shares = grounding_shares.tolist()
    return (
        find_within_cell_rank_correlation(shares, node_in_degrees, prepared.cells),
        find_within_cell_rank_correlation(shares, node_out_degrees, prepared.cells),
    )


def run_analysis(
    direction: Direction,
    analysis: tuple[str, int],
    counts: RunCounts,
    generators: tuple[random.Random, random.Random],
) -> AnalysisRow:
    """Run one analysis of list_analyses in one direction.

    Parameters
    ----------
    direction
        The direction.
    analysis
        (analysis kind, number of bands).
    counts
        The numbers of shuffles and resamples.
    generators
        The random generators of the shuffles and of the resampling.

    Returns
    -------
    AnalysisRow
        Every number of the analysis.
    """
    kind, band_count = analysis
    prepared = prepare_analysis(direction, kind, band_count)
    grounding_shares, translation_shares = find_point_shares(
        prepared.source, prepared.target
    )
    measures = measure_overlap(
        grounding_shares,
        translation_shares,
        prepared.cells,
        counts.shuffle_count,
        generators[0],
    )
    errors = find_monte_carlo_errors(
        prepared.source,
        prepared.target,
        prepared.cells,
        counts.resample_count,
        generators[1],
    )
    cell_description = describe_cells(prepared.cells)
    rank_correlations = find_rank_correlations(direction, prepared, grounding_shares)
    return AnalysisRow(
        direction=direction.name,
        analysis=kind,
        band_count=band_count,
        cycle_node_count=len(prepared.candidates),
        source_node_count=len(prepared.kept),
        cell_count=cell_description[0],
        median_cell_size=cell_description[1],
        small_cell_node_count=cell_description[2],
        coverage_share=find_coverage_share(
            direction, prepared.candidates, prepared.kept
        ),
        measures=measures,
        errors=errors,
        rank_correlation_in_degree=rank_correlations[0],
        rank_correlation_out_degree=rank_correlations[1],
    )
