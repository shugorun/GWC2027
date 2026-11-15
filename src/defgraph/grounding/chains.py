"""Markov chains of penalized grounding sets, and their snapshots.

Nothing here reads or writes a file. A Markov chain runs on one strongly
connected component (the Core). Its heat-bath updates and the random-order
pruning of its snapshots run in compiled code (compiled.py); this module
draws their random numbers from a random.Random generator, starts the
chain, takes the snapshots and checks every one of them with an
independent checker (checks.py) before it is used.

The nodes are numbered as index_graph(component) numbers them. A grounding
set is held through its rest: the nodes outside the set.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.graph.types import IndexedGraph
from defgraph.grounding.checks import check_minimal_grounding_set
from defgraph.grounding.compiled import (
    ComponentArrays,
    HeatBathDraws,
    RestState,
    SearchSpace,
    prune_in_random_order,
    run_heat_bath_updates,
)

# The four ways to start a chain (docs/grounding.md §2): all nodes in
# the set; a random-order grounding set; and the rule of the random-order
# grounding set applied to the nodes sorted by degree, taking low-degree
# nodes into the rest first (so that the set holds the high-degree nodes)
# or high-degree nodes first.
STARTS = ("all_nodes", "random_order", "low_degree_first", "high_degree_first")


@dataclass(frozen=True, slots=True)
class ChainSettings:
    """How long a Markov chain runs and how often it is looked at."""

    size_penalty: int
    burn_in_sweeps: int
    sweeps_between_snapshots: int
    snapshot_count: int

    def __post_init__(self) -> None:
        """Refuse a size penalty or a count below 1."""
        for value in (
            self.size_penalty,
            self.burn_in_sweeps,
            self.sweeps_between_snapshots,
            self.snapshot_count,
        ):
            if value < 1:
                message = f"chain settings must be at least 1: {self}"
                raise ValueError(message)


@dataclass(frozen=True, slots=True)
class ChainRun:
    """What one Markov chain gives.

    Row s of snapshots holds snapshot s as packed bits (numpy.packbits),
    one bit per node: 1 when the node is in the grounding set.
    sizes_before_pruning[s] and sizes_after_pruning[s] are the number of
    nodes in the set of snapshot s before and after random-order pruning.
    """

    snapshots: npt.NDArray[np.uint8]
    sizes_before_pruning: npt.NDArray[np.int64]
    sizes_after_pruning: npt.NDArray[np.int64]


def make_component_arrays(component: IndexedGraph) -> ComponentArrays:
    """Put the edges of a component into arrays for the compiled code.

    Parameters
    ----------
    component
        A strongly connected component; an edge goes from a node to a node
        it is used to define.

    Returns
    -------
    ComponentArrays
        For every node, the nodes it is used to define and the nodes used
        to define it, by number.
    """
    out_starts, out_targets = _pack_neighbors(component.out_neighbors)
    in_starts, in_sources = _pack_neighbors(component.in_neighbors)
    return ComponentArrays(out_starts, out_targets, in_starts, in_sources)


def _pack_neighbors(
    neighbors: tuple[tuple[int, ...], ...],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the start of each node's list and all lists one after another."""
    starts = np.zeros(len(neighbors) + 1, dtype=np.int64)
    packed: list[int] = []
    for node, node_neighbors in enumerate(neighbors):
        starts[node + 1] = starts[node] + len(node_neighbors)
        packed.extend(node_neighbors)
    return starts, np.array(packed, dtype=np.int64)


def new_rest_state(node_count: int) -> RestState:
    """Return the state in which every node is in the grounding set.

    Parameters
    ----------
    node_count
        The number of nodes of the component.

    Returns
    -------
    RestState
        An empty rest.
    """
    return RestState(
        is_in_rest=np.zeros(node_count, dtype=np.int8),
        position=np.full(node_count, -1, dtype=np.int64),
        topological_order=np.zeros(node_count, dtype=np.int64),
        rest_count=np.zeros(1, dtype=np.int64),
    )


def copy_rest_state(state: RestState) -> RestState:
    """Return a copy of a state that can change without changing the original.

    Parameters
    ----------
    state
        The rest.

    Returns
    -------
    RestState
        The same rest in new arrays.
    """
    return RestState(
        is_in_rest=state.is_in_rest.copy(),
        position=state.position.copy(),
        topological_order=state.topological_order.copy(),
        rest_count=state.rest_count.copy(),
    )


def new_search_space(node_count: int) -> SearchSpace:
    """Return working arrays for a component of node_count nodes.

    Parameters
    ----------
    node_count
        The number of nodes of the component.

    Returns
    -------
    SearchSpace
        Arrays with no node marked.
    """
    return SearchSpace(
        in_mark=np.zeros(node_count, dtype=np.int64),
        seen=np.zeros(node_count, dtype=np.int64),
        stamp=np.zeros(1, dtype=np.int64),
        stack=np.zeros(node_count, dtype=np.int64),
        reached=np.zeros(node_count, dtype=np.int64),
        before=np.zeros(node_count + 1, dtype=np.int64),
        after=np.zeros(node_count + 1, dtype=np.int64),
    )


def draw_heat_bath_numbers(
    generator: random.Random, node_count: int, update_count: int
) -> HeatBathDraws:
    """Draw the random numbers of update_count heat-bath updates.

    Parameters
    ----------
    generator
        The chain's random generator.
    node_count
        The number of nodes; each update picks one uniformly.
    update_count
        The number of updates.

    Returns
    -------
    HeatBathDraws
        For each update, the picked node (a uniform number times the node
        count, rounded down) and a uniform number between 0 and 1.
    """
    picked_nodes = np.zeros(update_count, dtype=np.int64)
    uniforms = np.zeros(update_count, dtype=np.float64)
    for index in range(update_count):
        picked_nodes[index] = int(generator.random() * node_count)
        uniforms[index] = generator.random()
    return HeatBathDraws(picked_nodes, uniforms)


def draw_visit_order(
    generator: random.Random, state: RestState
) -> npt.NDArray[np.int64]:
    """Put the nodes of the grounding set in a uniformly random order.

    Parameters
    ----------
    generator
        The chain's random generator.
    state
        The rest; the other nodes form the grounding set.

    Returns
    -------
    numpy.ndarray
        The nodes of the grounding set in random order. They are listed by
        number first, so that the order depends only on the generator.
    """
    set_nodes = np.flatnonzero(state.is_in_rest == 0).tolist()
    generator.shuffle(set_nodes)
    return np.array(set_nodes, dtype=np.int64)


def start_rest_state(
    start: str,
    component: IndexedGraph,
    arrays: ComponentArrays,
    generator: random.Random,
) -> RestState:
    """Return the first state of a chain, made by one of the four ways to start.

    Parameters
    ----------
    start
        One of STARTS.
    component
        The component; its edges give each node's degree.
    arrays
        The same edges for the compiled code.
    generator
        The chain's random generator.

    Returns
    -------
    RestState
        The rest of the first grounding set.

    Raises
    ------
    ValueError
        If start is not one of STARTS.
    """
    if start not in STARTS:
        message = f"unknown way to start a chain: {start}"
        raise ValueError(message)
    node_count = len(component.nodes)
    state = new_rest_state(node_count)
    if start == "all_nodes":
        return state
    tie_breaks = []
    for _ in range(node_count):
        tie_breaks.append(generator.random())
    if start == "random_order":
        visit = sorted(range(node_count), key=lambda node: tie_breaks[node])
    else:
        sign = 1 if start == "low_degree_first" else -1
        degrees = _count_degrees(component)
        visit = sorted(
            range(node_count),
            key=lambda node: (sign * degrees[node], tie_breaks[node]),
        )
    space = new_search_space(node_count)
    prune_in_random_order(np.array(visit, dtype=np.int64), state, arrays, space)
    return state


def _count_degrees(component: IndexedGraph) -> list[int]:
    """Return each node's number of edges in plus edges out inside the component."""
    degrees = []
    for node in range(len(component.nodes)):
        in_count = len(component.in_neighbors[node])
        degrees.append(in_count + len(component.out_neighbors[node]))
    return degrees


def run_sweeps(
    sweep_count: int,
    settings: ChainSettings,
    generator: random.Random,
    chain: tuple[RestState, ComponentArrays, SearchSpace],
) -> None:
    """Run sweep_count sweeps of heat-bath updates on the chain's state.

    Parameters
    ----------
    sweep_count
        The number of sweeps; a sweep has one update per node.
    settings
        The chain settings; their size penalty sets the updates.
    generator
        The chain's random generator.
    chain
        The rest (changed in place), the edges and working arrays.
    """
    state, arrays, space = chain
    node_count = state.is_in_rest.shape[0]
    put_in_probability = 1.0 / (1.0 + settings.size_penalty)
    for _ in range(sweep_count):
        draws = draw_heat_bath_numbers(generator, node_count, node_count)
        run_heat_bath_updates(draws, put_in_probability, state, arrays, space)


def take_snapshot(
    component: IndexedGraph,
    generator: random.Random,
    chain: tuple[RestState, ComponentArrays, SearchSpace],
) -> npt.NDArray[np.int8]:
    """Copy the chain's set, prune the copy in random order, and check it.

    Parameters
    ----------
    component
        The component, for the independent check.
    generator
        The chain's random generator.
    chain
        The rest (left unchanged), the edges and working arrays.

    Returns
    -------
    numpy.ndarray
        is_in_rest of the pruned copy: 1 for a node of the rest, 0 for a node
        of the minimal grounding set.
    """
    state, arrays, space = chain
    pruned = copy_rest_state(state)
    visit = draw_visit_order(generator, pruned)
    prune_in_random_order(visit, pruned, arrays, space)
    check_minimal_grounding_set(component, pruned.is_in_rest.tolist())
    return pruned.is_in_rest


def run_markov_chain(
    component: IndexedGraph,
    start: str,
    settings: ChainSettings,
    generator: random.Random,
) -> ChainRun:
    """Run one Markov chain and return its checked snapshots.

    Parameters
    ----------
    component
        The component (the Core); an edge goes from a node to a node it is
        used to define.
    start
        The way to start, one of STARTS.
    settings
        The size penalty, the burn-in, the sweeps between snapshots and the
        number of snapshots.
    generator
        The chain's own random generator.

    Returns
    -------
    ChainRun
        The snapshots and the sizes of their sets before and after pruning.
    """
    node_count = len(component.nodes)
    arrays = make_component_arrays(component)
    state = start_rest_state(start, component, arrays, generator)
    chain = (state, arrays, new_search_space(node_count))
    run_sweeps(settings.burn_in_sweeps, settings, generator, chain)
    byte_count = (node_count + 7) // 8
    snapshots = np.zeros((settings.snapshot_count, byte_count), dtype=np.uint8)
    sizes_before = np.zeros(settings.snapshot_count, dtype=np.int64)
    sizes_after = np.zeros(settings.snapshot_count, dtype=np.int64)
    for index in range(settings.snapshot_count):
        run_sweeps(settings.sweeps_between_snapshots, settings, generator, chain)
        sizes_before[index] = node_count - int(state.rest_count[0])
        pruned_is_in_rest = take_snapshot(component, generator, chain)
        in_set = (1 - pruned_is_in_rest).astype(np.uint8)
        snapshots[index] = np.packbits(in_set)
        sizes_after[index] = int(in_set.sum())
    return ChainRun(snapshots, sizes_before, sizes_after)


def draw_random_order_sets(
    component: IndexedGraph, draw_count: int, generator: random.Random
) -> ChainRun:
    """Draw random-order grounding sets independently, each checked before it is used.

    Each draw starts with every node in the set and prunes it in a uniformly
    random order of all nodes, which gives the random-order grounding set.

    Parameters
    ----------
    component
        The component (the Core).
    draw_count
        The number of sets drawn.
    generator
        The random generator of this group of draws.

    Returns
    -------
    ChainRun
        The drawn sets as snapshots; every size before pruning is the number
        of nodes.
    """
    node_count = len(component.nodes)
    arrays = make_component_arrays(component)
    space = new_search_space(node_count)
    byte_count = (node_count + 7) // 8
    snapshots = np.zeros((draw_count, byte_count), dtype=np.uint8)
    sizes_after = np.zeros(draw_count, dtype=np.int64)
    for index in range(draw_count):
        state = new_rest_state(node_count)
        visit = draw_visit_order(generator, state)
        prune_in_random_order(visit, state, arrays, space)
        check_minimal_grounding_set(component, state.is_in_rest.tolist())
        in_set = (1 - state.is_in_rest).astype(np.uint8)
        snapshots[index] = np.packbits(in_set)
        sizes_after[index] = int(in_set.sum())
    sizes_before = np.full(draw_count, node_count, dtype=np.int64)
    return ChainRun(snapshots, sizes_before, sizes_after)
