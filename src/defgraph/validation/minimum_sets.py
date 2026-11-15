"""Every minimum grounding set of a small graph, and the minimum-set share.

Nothing here reads or writes a file. A minimum grounding set is the
complement of a largest rest that holds no cycle. On a graph of at most
LISTING_LIMIT nodes every rest is listed (exact.list_rest_sets), so the
minimum sets are found exactly. On larger sampled subgraphs, CP-SAT finds
the smallest size and then lists the sets of that size one by one, each
new set forbidden from repeating an old one. CP-SAT runs on one worker
with a fixed seed and a deterministic time limit, so a subgraph that is
listed on one machine is listed the same way on another. Every set found
is checked with checks.check_minimal_grounding_set.
"""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from defgraph.graph.types import IndexedGraph
from defgraph.grounding.checks import check_minimal_grounding_set
from defgraph.grounding.exact import list_rest_sets

LISTED = "listed"
TOO_MANY = "too_many"
UNSOLVED = "unsolved"
# The most minimum grounding sets listed for one subgraph; one with more is
# skipped and counted.
MAX_LISTED_SETS = 3000
# The deterministic time CP-SAT may take for one solve, in its own units
# (about seconds on a recent machine, but the same on every machine).
DETERMINISTIC_TIME_LIMIT = 20.0
CP_SAT_SEED = 1


@dataclass(frozen=True, slots=True)
class MinimumSetListing:
    """The minimum grounding sets of a graph, or why they were not all listed.

    status is LISTED, TOO_MANY or UNSOLVED. sets holds each minimum
    grounding set as bits (bit i set when node i is in it), sorted, when
    the status is LISTED, and is empty otherwise.
    """

    status: str
    sets: tuple[int, ...]


def list_minimum_sets_exactly(graph: IndexedGraph) -> MinimumSetListing:
    """List every minimum grounding set by listing every rest.

    Parameters
    ----------
    graph
        A strongly connected graph of at most exact.LISTING_LIMIT nodes.

    Returns
    -------
    MinimumSetListing
        LISTED, with the complements of the largest rests, each checked.
    """
    rest_sets = list_rest_sets(graph)
    largest = max(rest.bit_count() for rest in rest_sets)
    all_nodes = (1 << len(graph.nodes)) - 1
    minimum_sets = []
    for rest in rest_sets:
        if rest.bit_count() == largest:
            minimum_sets.append(all_nodes & ~rest)
    _check_sets(graph, minimum_sets)
    return MinimumSetListing(LISTED, tuple(sorted(minimum_sets)))


def list_minimum_sets_with_cp_sat(graph: IndexedGraph) -> MinimumSetListing:
    """List every minimum grounding set with CP-SAT.

    The model gives each node a flag (in the set) and a place; an edge whose
    two nodes are both outside the set must go from an earlier place to a
    later one, so the rest holds no cycle.

    Parameters
    ----------
    graph
        A strongly connected graph.

    Returns
    -------
    MinimumSetListing
        LISTED with every minimum set, each checked; TOO_MANY when there
        are more than MAX_LISTED_SETS; UNSOLVED when a solve ran out of its
        deterministic time.

    Raises
    ------
    ValueError
        If CP-SAT gives any other status, which only a broken model can.
    """
    model, in_set = _build_model(graph)
    model.minimize(sum(in_set))
    solver = _make_solver()
    status = solver.solve(model)
    if status in (cp_model.UNKNOWN, cp_model.FEASIBLE):
        return MinimumSetListing(UNSOLVED, ())
    if status != cp_model.OPTIMAL:
        # The set of all nodes is always a grounding set, so any other status
        # can only come from a broken model.
        message = (
            f"CP-SAT gave status {solver.status_name(status)} for the smallest size"
        )
        raise ValueError(message)
    smallest = round(solver.objective_value)
    listing_model, listing_in_set = _build_model(graph)
    listing_model.add(sum(listing_in_set) == smallest)
    return _list_sets_of_size(graph, listing_model, listing_in_set, smallest)


def _build_model(graph: IndexedGraph) -> tuple[cp_model.CpModel, list[cp_model.IntVar]]:
    """Build the model whose solutions are the grounding sets, with no objective."""
    node_count = len(graph.nodes)
    model = cp_model.CpModel()
    in_set = []
    places = []
    for node in range(node_count):
        in_set.append(model.new_bool_var(f"in_set_{node}"))
        places.append(model.new_int_var(0, node_count - 1, f"place_{node}"))
    for source, targets in enumerate(graph.out_neighbors):
        for target in targets:
            enforced = [in_set[source].Not(), in_set[target].Not()]
            model.add(places[source] + 1 <= places[target]).only_enforce_if(enforced)
    return model, in_set


def _make_solver() -> cp_model.CpSolver:
    """Return a solver on one worker, with a fixed seed and deterministic time."""
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = CP_SAT_SEED
    solver.parameters.max_deterministic_time = DETERMINISTIC_TIME_LIMIT
    return solver


def _list_sets_of_size(
    graph: IndexedGraph,
    model: cp_model.CpModel,
    in_set: list[cp_model.IntVar],
    smallest: int,
) -> MinimumSetListing:
    """Find sets of the smallest size one by one, forbidding each found set again."""
    solver = _make_solver()
    found: list[int] = []
    while len(found) <= MAX_LISTED_SETS:
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            _check_sets(graph, found)
            return MinimumSetListing(LISTED, tuple(sorted(found)))
        if status == cp_model.UNKNOWN:
            return MinimumSetListing(UNSOLVED, ())
        if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            message = f"CP-SAT gave status {solver.status_name(status)} while listing"
            raise ValueError(message)
        node_set = 0
        members = []
        for node, flag in enumerate(in_set):
            if solver.value(flag):
                node_set |= 1 << node
                members.append(flag)
        found.append(node_set)
        model.add(sum(members) <= smallest - 1)
    return MinimumSetListing(TOO_MANY, ())


def _check_sets(graph: IndexedGraph, node_sets: list[int]) -> None:
    """Check every set, and that all have one size, before they are used."""
    if not node_sets:
        message = "no minimum grounding set was found"
        raise ValueError(message)
    sizes = set()
    for node_set in node_sets:
        is_in_rest = []
        for node in range(len(graph.nodes)):
            is_in_rest.append(0 if node_set >> node & 1 else 1)
        check_minimal_grounding_set(graph, is_in_rest)
        sizes.add(node_set.bit_count())
    if len(sizes) != 1 or len(set(node_sets)) != len(node_sets):
        message = "the minimum grounding sets found differ in size or repeat"
        raise ValueError(message)


def find_minimum_set_shares(
    node_count: int, minimum_sets: tuple[int, ...]
) -> list[float]:
    """Return each node's minimum-set share: the share of minimum sets holding it.

    Parameters
    ----------
    node_count
        The number of nodes.
    minimum_sets
        Every minimum grounding set, as bits.

    Returns
    -------
    list[float]
        Item i is the share of the sets that hold node i.
    """
    counts = [0] * node_count
    for node_set in minimum_sets:
        for node in range(node_count):
            if node_set >> node & 1:
                counts[node] += 1
    shares = []
    for count in counts:
        shares.append(count / len(minimum_sets))
    return shares
