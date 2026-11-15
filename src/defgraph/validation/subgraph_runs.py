"""Draw the sampled subgraphs of one graph and compute their shares.

Nothing here reads or writes a file. Subgraphs are drawn one after another
from one generator: a target size is drawn uniformly over all the size
ranges of a draw, a subgraph is grown toward it, and it is kept when its
size falls in a size range that is not yet full, it is not a subgraph
already kept, and every minimum grounding set of it has been listed. In
the draw of small subgraphs the sets are listed exactly and the shares
computed exactly; in the draw of larger ones CP-SAT lists the sets, a
subgraph it cannot list is skipped and counted, and the shares are
estimated. Every grown subgraph is counted once, by what became of it.
Kept subgraphs get their shares in up to worker_count processes; each
subgraph's generators are seeded by its role, so the results do not depend
on the number of workers.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from defgraph.graph.rules import index_graph
from defgraph.graph.types import DefinitionGraph, IndexedGraph, format_graph_path
from defgraph.validation.minimum_sets import (
    LISTED,
    MinimumSetListing,
    list_minimum_sets_exactly,
    list_minimum_sets_with_cp_sat,
)
from defgraph.validation.sampled_subgraphs import (
    find_size_range,
    grow_subgraph_nodes,
    make_subgraph,
)
from defgraph.validation.subgraph_shares import (
    EstimateSettings,
    SubgraphShares,
    estimate_subgraph_shares,
    find_exact_subgraph_shares,
)

SMALL_SIZE_RANGES = ((6, 9), (10, 12), (13, 16))
MID_SIZE_RANGES = ((20, 29), (30, 44), (45, 60))
# A draw that needs more than this many subgraphs grown per subgraph kept
# stops: a size range would then be nearly out of reach.
MAX_GROWN_PER_KEPT = 1000


@dataclass(frozen=True, slots=True)
class SampledSubgraph:
    """A kept sampled subgraph and its minimum grounding sets.

    size_range names the range of node counts it was kept in, such as
    "6-9"; number counts the kept subgraphs of that range from 0;
    node_numbers are its nodes' Core numbers, sorted; minimum_sets hold its
    minimum grounding sets as bits of its own node order; is_exact is True
    when its shares are computed exactly.
    """

    size_range: str
    number: int
    node_numbers: tuple[int, ...]
    minimum_sets: tuple[int, ...]
    is_exact: bool


@dataclass
class DrawCounts:
    """What became of every subgraph one draw grew.

    Each grown subgraph is counted in exactly one of: without_path_back
    (its start node had no path back to itself), outside_open_ranges (its
    size was in no size range, or in one already full), duplicates (the
    same nodes as a subgraph already kept), skipped (by (size range,
    reason): CP-SAT found too many minimum sets, too_many, or ran out of
    time, unsolved), and kept.
    """

    grown: int = 0
    without_path_back: int = 0
    outside_open_ranges: int = 0
    duplicates: int = 0
    kept: int = 0
    skipped: dict[tuple[str, str], int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DrawPlan:
    """What one draw keeps: per_range subgraphs in each size range.

    size_ranges holds (smallest, largest) numbers of nodes, in increasing
    order; is_exact says whether its subgraphs are listed and computed
    exactly.
    """

    size_ranges: tuple[tuple[int, int], ...]
    per_range: int
    is_exact: bool


def name_size_range(size_range: tuple[int, int]) -> str:
    """Return a size range's name, such as "6-9".

    Parameters
    ----------
    size_range
        The smallest and largest number of nodes.

    Returns
    -------
    str
        Both numbers joined by "-".
    """
    return f"{size_range[0]}-{size_range[1]}"


def draw_subgraphs(
    core: DefinitionGraph, plan: DrawPlan, generator: random.Random
) -> tuple[list[SampledSubgraph], DrawCounts]:
    """Draw plan.per_range subgraphs in each size range, listing their minimum sets.

    Parameters
    ----------
    core
        The Core of a graph.
    plan
        The size ranges, how many subgraphs each keeps, and whether they
        are computed exactly.
    generator
        The random generator of this draw.

    Returns
    -------
    tuple[list[SampledSubgraph], DrawCounts]
        The kept subgraphs in the order they were kept, and the counts.

    Raises
    ------
    ValueError
        If more than MAX_GROWN_PER_KEPT subgraphs per kept one are grown.
    """
    indexed_core = index_graph(core)
    kept_counts = [0] * len(plan.size_ranges)
    counts = DrawCounts()
    kept: list[SampledSubgraph] = []
    kept_node_sets: set[tuple[int, ...]] = set()
    grown_limit = MAX_GROWN_PER_KEPT * plan.per_range * len(plan.size_ranges)
    while min(kept_counts) < plan.per_range:
        if counts.grown >= grown_limit:
            message = f"size ranges {plan.size_ranges} could not be filled"
            raise ValueError(message)
        node_numbers = _grow(indexed_core, plan, generator, counts)
        if node_numbers is None:
            continue
        open_range = _find_open_range(node_numbers, plan, kept_counts)
        if open_range is None:
            counts.outside_open_ranges += 1
            continue
        if tuple(node_numbers) in kept_node_sets:
            counts.duplicates += 1
            continue
        range_name = name_size_range(plan.size_ranges[open_range])
        listing = _list_minimum_sets(core, node_numbers, is_exact=plan.is_exact)
        if listing.status != LISTED:
            key = (range_name, listing.status)
            counts.skipped[key] = counts.skipped.get(key, 0) + 1
            continue
        kept.append(
            SampledSubgraph(
                range_name,
                kept_counts[open_range],
                tuple(node_numbers),
                listing.sets,
                plan.is_exact,
            )
        )
        kept_node_sets.add(tuple(node_numbers))
        kept_counts[open_range] += 1
    counts.kept = len(kept)
    return kept, counts


def _grow(
    indexed_core: IndexedGraph,
    plan: DrawPlan,
    generator: random.Random,
    counts: DrawCounts,
) -> list[int] | None:
    """Draw a target size and grow one subgraph toward it, counting the outcome."""
    counts.grown += 1
    smallest = plan.size_ranges[0][0]
    largest = plan.size_ranges[-1][1]
    target_size = generator.randint(smallest, largest)
    node_numbers = grow_subgraph_nodes(indexed_core, target_size, largest, generator)
    if node_numbers is None:
        counts.without_path_back += 1
    return node_numbers


def _find_open_range(
    node_numbers: list[int], plan: DrawPlan, kept_counts: list[int]
) -> int | None:
    """Return the size range of a subgraph when it is not yet full, else None."""
    size_range = find_size_range(len(node_numbers), plan.size_ranges)
    if size_range is None or kept_counts[size_range] >= plan.per_range:
        return None
    return size_range


def _list_minimum_sets(
    core: DefinitionGraph, node_numbers: list[int], *, is_exact: bool
) -> MinimumSetListing:
    """List a subgraph's minimum sets, exactly or with CP-SAT."""
    indexed = index_graph(make_subgraph(core, node_numbers))
    if is_exact:
        return list_minimum_sets_exactly(indexed)
    return list_minimum_sets_with_cp_sat(indexed)


def _find_shares(
    job: tuple[DefinitionGraph, SampledSubgraph, int, EstimateSettings],
) -> SubgraphShares:
    """Compute one subgraph's shares; top-level, so that a process can run it."""
    core, subgraph, main_seed, settings = job
    indexed = index_graph(make_subgraph(core, subgraph.node_numbers))
    if subgraph.is_exact:
        return find_exact_subgraph_shares(indexed)
    graph_path = format_graph_path(core.graph_id)
    role = ("validation", graph_path, subgraph.size_range, subgraph.number)
    return estimate_subgraph_shares(indexed, main_seed, role, settings)


def find_all_shares(
    core: DefinitionGraph,
    subgraphs: Sequence[SampledSubgraph],
    main_seed: int,
    worker_count: int,
    settings: EstimateSettings,
) -> list[SubgraphShares]:
    """Compute the shares of every kept subgraph, in up to worker_count processes.

    Parameters
    ----------
    core
        The Core of the graph.
    subgraphs
        The kept subgraphs.
    main_seed
        The main seed; with the graph, size range and number of a subgraph,
        it gives the seeds of its chains and draws.
    worker_count
        How many processes may run at once; 1 computes here.
    settings
        The lengths of the chains and the number of draws of subgraphs
        whose shares are estimated.

    Returns
    -------
    list[SubgraphShares]
        One per subgraph, in the order given.
    """
    jobs = []
    for subgraph in subgraphs:
        jobs.append((core, subgraph, main_seed, settings))
    if worker_count == 1:
        return [_find_shares(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_find_shares, jobs))
