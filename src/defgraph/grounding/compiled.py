"""Heat-bath updates and random-order pruning, compiled with numba.

Nothing here reads or writes a file. A grounding set of a component is
held through the rest: the nodes outside the set, which hold no cycle.
The rest is held in a topological order: every edge between two nodes of
the rest points forward. A node that is in the set can leave it exactly
when it closes no cycle with the rest, that is, when no path through the
rest leads from a node it is used to define back to a node used to define
it. A path only moves forward in the order, so the search looks only at
nodes of the rest placed no later than the last one used to define it.
When the node joins the rest, the nodes of the rest it reaches are moved
after it, as in the algorithm of Pearce and Kelly (2006) for one new node.

The nodes are numbered as index_graph(component) numbers them. Every array
has one place per node unless its description says otherwise.
"""

from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np
import numpy.typing as npt


class ComponentArrays(NamedTuple):
    """The edges of a component in arrays that compiled code can read.

    The nodes that node i is used to define are
    out_targets[out_starts[i]:out_starts[i + 1]], and the nodes used to
    define it are in_sources[in_starts[i]:in_starts[i + 1]].
    """

    out_starts: npt.NDArray[np.int64]
    out_targets: npt.NDArray[np.int64]
    in_starts: npt.NDArray[np.int64]
    in_sources: npt.NDArray[np.int64]


class RestState(NamedTuple):
    """The rest of a grounding set (the nodes outside it), in a topological order.

    - is_in_rest[i] is 1 when node i is outside the grounding set, else 0.
    - topological_order[p] is the node of the rest at place p, for p below
      rest_count[0]; position[i] is node i's place, or -1 when node i is in
      the grounding set.
    """

    is_in_rest: npt.NDArray[np.int8]
    position: npt.NDArray[np.int64]
    topological_order: npt.NDArray[np.int64]
    rest_count: npt.NDArray[np.int64]


class SearchSpace(NamedTuple):
    """Working arrays of the search for a cycle, reused from one node to the next.

    A node is marked by writing the current stamp[0] into in_mark (a node of
    the rest used to define the node looked at) or seen (a node of the rest
    reached from it), so nothing has to be cleared between searches. stack,
    reached, before and after hold node numbers.
    """

    in_mark: npt.NDArray[np.int64]
    seen: npt.NDArray[np.int64]
    stamp: npt.NDArray[np.int64]
    stack: npt.NDArray[np.int64]
    reached: npt.NDArray[np.int64]
    before: npt.NDArray[np.int64]
    after: npt.NDArray[np.int64]


class HeatBathDraws(NamedTuple):
    """The random numbers of a run of heat-bath updates, one place per update.

    picked_nodes holds the node each update looks at, and uniforms a number
    drawn uniformly between 0 and 1 that decides what happens to it.
    """

    picked_nodes: npt.NDArray[np.int64]
    uniforms: npt.NDArray[np.float64]


@numba.njit(cache=True)
def _put(node: int, place: int, state: RestState) -> None:
    """Write node at place in the topological order."""
    state.topological_order[place] = node
    state.position[node] = place


@numba.njit(cache=True)
def _mark_rest_in_neighbors(
    node: int, state: RestState, component: ComponentArrays, space: SearchSpace
) -> int:
    """Mark the nodes of the rest used to define node; return their last place or -1."""
    space.stamp[0] += 1
    stamp = space.stamp[0]
    last_place = -1
    for edge in range(component.in_starts[node], component.in_starts[node + 1]):
        source = component.in_sources[edge]
        place = state.position[source]
        if place >= 0:
            space.in_mark[source] = stamp
            last_place = max(last_place, place)
    return last_place


@numba.njit(cache=True)
def _push_if_new(
    candidate: int,
    last_place: int,
    stack_size: int,
    state: RestState,
    space: SearchSpace,
) -> int:
    """Push a node of the rest placed no later than last_place; return the stack size.

    Return -1 when the candidate is used to define the node looked at: the
    path to it then closes a cycle.
    """
    place = state.position[candidate]
    if place < 0 or place > last_place:
        return stack_size
    stamp = space.stamp[0]
    if space.in_mark[candidate] == stamp:
        return -1
    if space.seen[candidate] == stamp:
        return stack_size
    space.seen[candidate] = stamp
    space.stack[stack_size] = candidate
    return stack_size + 1


@numba.njit(cache=True)
def _push_out_neighbors(
    node: int,
    last_place: int,
    stack_size: int,
    arrays: tuple[RestState, ComponentArrays, SearchSpace],
) -> int:
    """Push the new nodes of the rest that node helps define; -1 on a cycle."""
    state, component, space = arrays
    for edge in range(component.out_starts[node], component.out_starts[node + 1]):
        target = component.out_targets[edge]
        stack_size = _push_if_new(target, last_place, stack_size, state, space)
        if stack_size < 0:
            return -1
    return stack_size


@numba.njit(cache=True)
def _search_forward(
    node: int,
    last_place: int,
    state: RestState,
    component: ComponentArrays,
    space: SearchSpace,
) -> int:
    """Collect in space.reached the nodes of the rest node reaches up to last_place.

    Return how many there are, or -1 when one of them is used to define
    node, so that node closes a cycle with the rest.
    """
    arrays = (state, component, space)
    stack_size = _push_out_neighbors(node, last_place, 0, arrays)
    reached_count = 0
    while stack_size > 0:
        stack_size -= 1
        current = space.stack[stack_size]
        space.reached[reached_count] = current
        reached_count += 1
        stack_size = _push_out_neighbors(current, last_place, stack_size, arrays)
    return reached_count if stack_size >= 0 else -1


@numba.njit(cache=True)
def _shift_right(start: int, state: RestState) -> None:
    """Move every node of the rest from place start onward one place to the right."""
    for place in range(state.rest_count[0], start, -1):
        _put(state.topological_order[place - 1], place, state)


@numba.njit(cache=True)
def _rebuild_stretch(
    node: int, first_place: int, last_place: int, state: RestState, space: SearchSpace
) -> None:
    """Rewrite places first_place to last_place + 1 with node in the middle.

    The nodes of the stretch that node reaches come after it, the others
    before it, each group in its old order. Place last_place + 1 is free
    when this is called.
    """
    stamp = space.stamp[0]
    before_count = 0
    after_count = 0
    for place in range(first_place, last_place + 1):
        current = state.topological_order[place]
        if space.seen[current] == stamp:
            space.after[after_count] = current
            after_count += 1
        else:
            space.before[before_count] = current
            before_count += 1
    place = first_place
    for index in range(before_count):
        _put(space.before[index], place + index, state)
    _put(node, place + before_count, state)
    for index in range(after_count):
        _put(space.after[index], place + before_count + 1 + index, state)


@numba.njit(cache=True)
def _place_node(
    node: int, last_place: int, reached_count: int, state: RestState, space: SearchSpace
) -> None:
    """Add node to the rest, right after the last node of the rest used to define it."""
    _shift_right(last_place + 1, state)
    if reached_count == 0:
        _put(node, last_place + 1, state)
    else:
        first_place = last_place
        for index in range(reached_count):
            first_place = min(first_place, state.position[space.reached[index]])
        _rebuild_stretch(node, first_place, last_place, state, space)
    state.rest_count[0] += 1
    state.is_in_rest[node] = 1


@numba.njit(cache=True)
def add_if_no_cycle(
    node: int, state: RestState, component: ComponentArrays, space: SearchSpace
) -> bool:
    """Take node out of the grounding set when it closes no cycle with the rest.

    Parameters
    ----------
    node
        A node of the grounding set.
    state
        The rest, changed in place.
    component
        The edges of the component.
    space
        Working arrays.

    Returns
    -------
    bool
        True when node left the grounding set (it was redundant), False
        when it stays (it is essential).
    """
    last_place = _mark_rest_in_neighbors(node, state, component, space)
    reached_count = 0
    if last_place >= 0:
        reached_count = _search_forward(node, last_place, state, component, space)
        if reached_count < 0:
            return False
    _place_node(node, last_place, reached_count, state, space)
    return True


@numba.njit(cache=True)
def put_in_set(node: int, state: RestState) -> None:
    """Put a node of the rest into the grounding set; the others keep their order.

    Parameters
    ----------
    node
        A node of the rest.
    state
        The rest, changed in place.
    """
    count = state.rest_count[0]
    for place in range(state.position[node], count - 1):
        _put(state.topological_order[place + 1], place, state)
    state.position[node] = -1
    state.is_in_rest[node] = 0
    state.rest_count[0] = count - 1


@numba.njit(cache=True)
def run_heat_bath_updates(
    draws: HeatBathDraws,
    put_in_probability: float,
    state: RestState,
    component: ComponentArrays,
    space: SearchSpace,
) -> None:
    """Run one heat-bath update for each pair of random numbers in draws.

    An update looks at its picked node. With probability put_in_probability
    (one over one plus the size penalty) the node is put in the grounding
    set; otherwise it is taken out of the set, unless it closes a cycle with
    the rest.

    Parameters
    ----------
    draws
        The picked node and the uniform number of each update.
    put_in_probability
        One over one plus the size penalty.
    state
        The rest, changed in place.
    component
        The edges of the component.
    space
        Working arrays.
    """
    for index in range(draws.picked_nodes.shape[0]):
        node = draws.picked_nodes[index]
        if draws.uniforms[index] < put_in_probability:
            if state.is_in_rest[node] == 1:
                put_in_set(node, state)
        elif state.is_in_rest[node] == 0:
            add_if_no_cycle(node, state, component, space)


@numba.njit(cache=True)
def prune_in_random_order(
    visit_order: npt.NDArray[np.int64],
    state: RestState,
    component: ComponentArrays,
    space: SearchSpace,
) -> None:
    """Random-order pruning: remove each node that is redundant when it is visited.

    Parameters
    ----------
    visit_order
        The nodes of the grounding set, in a uniformly random order.
    state
        The rest, changed in place. Afterwards the grounding set is
        minimal.
    component
        The edges of the component.
    space
        Working arrays.
    """
    for node in visit_order:
        if state.is_in_rest[node] == 0:
            add_if_no_cycle(node, state, component, space)
