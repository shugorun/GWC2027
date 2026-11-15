"""Independent checks of a Kernel and of components (docs/kernel_and_core.md §4).

Each check tests an answer against what defines it, without the method
that found it: find_kernel removes nodes one by one and NetworkX finds the
components, while these checks only look at the edges around the answer.
Each raises ValueError at the first problem it finds. An answer that fails
is a bug in this code, never something to work around.
"""

from __future__ import annotations

from defgraph.graph.types import DefinitionGraph, Edge, Node, format_graph_path


def check_kernel(graph: DefinitionGraph, kernel: DefinitionGraph) -> None:
    """Check that `kernel` is the Kernel of `graph`.

    The nodes from which a cycle can be reached are exactly the Kernel's
    when three things hold. Each Kernel node has an edge out to another,
    so a walk from it never has to stop and must come back to a node it
    has met. No edge enters the Kernel from outside, so a walk from
    outside stays outside. And the nodes outside hold no cycle.

    Parameters
    ----------
    graph
        A definition graph.
    kernel
        The answer to check.

    Raises
    ------
    ValueError
        If the answer has another GraphId, a node that is not the graph's,
        not every edge of the graph between its nodes, or breaks one of the
        three properties above.
    """
    graph_path = format_graph_path(graph.graph_id)
    part_names = ["the Kernel"]
    part_by_node = _number_parts_by_node(graph, (kernel,), part_names)
    _check_edges_of_parts(graph, (kernel,), part_by_node, part_names)
    kernel_nodes = set(kernel.nodes)

    nodes_with_edge_out = set()
    for edge in kernel.edges:
        nodes_with_edge_out.add(edge.source)
    for node in kernel.nodes:
        if node not in nodes_with_edge_out:
            message = f"{graph_path}: {node} of the Kernel has no edge out to it"
            raise ValueError(message)

    outside_edges = []
    for edge in graph.edges:
        is_source_inside = edge.source in kernel_nodes
        is_target_inside = edge.target in kernel_nodes
        if is_target_inside and not is_source_inside:
            message = f"{graph_path}: {edge} enters the Kernel from outside"
            raise ValueError(message)
        if not is_source_inside and not is_target_inside:
            outside_edges.append(edge)
    if _has_cycle(_number_edges(graph, outside_edges)):
        message = f"{graph_path}: the nodes outside the Kernel hold a cycle"
        raise ValueError(message)


def check_components(
    graph: DefinitionGraph, components: tuple[DefinitionGraph, ...]
) -> None:
    """Check that `components` are the components with a cycle of `graph`.

    They are exactly those when each is strongly connected and has two or
    more nodes, and the graph with each component drawn together into one
    node has no cycle: a cycle there would join two components, or a
    component and a node outside them, into a larger one. Each component
    has two or more nodes already, since a DefinitionGraph has an edge and
    no edge is a self-loop.

    Parameters
    ----------
    graph
        A definition graph.
    components
        The answer to check, numbered as find_components() numbers them.

    Raises
    ------
    ValueError
        If a component has another GraphId, a node that is not the graph's,
        not every edge of the graph between its nodes, or a node of another
        component; if one is not strongly connected; if the graph drawn
        together has a cycle; or if the components are not in the order of
        docs/kernel_and_core.md §2.
    """
    graph_path = format_graph_path(graph.graph_id)
    part_names = []
    for component_number in range(len(components)):
        part_names.append(f"component {component_number}")
    component_by_node = _number_parts_by_node(graph, components, part_names)
    _check_edges_of_parts(graph, components, component_by_node, part_names)
    for component_number, component in enumerate(components):
        if not _is_strongly_connected(component):
            message = (
                f"{graph_path}: component {component_number} is not strongly connected"
            )
            raise ValueError(message)

    group_pairs = _number_edges_between_groups(
        graph, component_by_node, len(components)
    )
    if _has_cycle(group_pairs):
        message = f"{graph_path}: drawn together, the components still hold a cycle"
        raise ValueError(message)
    _check_component_order(graph, components)


def _number_parts_by_node(
    graph: DefinitionGraph, parts: tuple[DefinitionGraph, ...], part_names: list[str]
) -> dict[Node, int]:
    """Map each node of the parts to the number of its part, checking the nodes.

    Raises ValueError unless every part has the graph's GraphId, every node
    of a part is a node of the graph, and no node is in two parts.
    """
    graph_path = format_graph_path(graph.graph_id)
    graph_nodes = set(graph.nodes)
    part_by_node: dict[Node, int] = {}
    for part_number, part in enumerate(parts):
        part_name = part_names[part_number]
        if part.graph_id != graph.graph_id:
            message = f"{graph_path}: {part_name} is part of another graph"
            raise ValueError(message)
        for node in part.nodes:
            if node not in graph_nodes:
                message = (
                    f"{graph_path}: {part_name} has a node that is not the graph's"
                )
                raise ValueError(message)
            if node in part_by_node:
                earlier_name = part_names[part_by_node[node]]
                message = f"{graph_path}: {node} is in {earlier_name} and {part_name}"
                raise ValueError(message)
            part_by_node[node] = part_number
    return part_by_node


def _check_edges_of_parts(
    graph: DefinitionGraph,
    parts: tuple[DefinitionGraph, ...],
    part_by_node: dict[Node, int],
    part_names: list[str],
) -> None:
    """Raise ValueError unless each part holds every graph edge between its nodes.

    The edges of the graph are walked once for all the parts, so that a
    graph with thousands of small components is checked as fast as one
    with a few. The order of each part's edges is the file order, which
    DefinitionGraph has already checked.
    """
    edges_by_part: list[list[Edge]] = []
    for _ in parts:
        edges_by_part.append([])
    for edge in graph.edges:
        source_part = part_by_node.get(edge.source)
        if source_part is not None and part_by_node.get(edge.target) == source_part:
            edges_by_part[source_part].append(edge)
    for part_number, part in enumerate(parts):
        if tuple(edges_by_part[part_number]) != part.edges:
            graph_path = format_graph_path(graph.graph_id)
            part_name = part_names[part_number]
            message = (
                f"{graph_path}: {part_name} does not hold every edge between its nodes"
            )
            raise ValueError(message)


def _is_strongly_connected(part: DefinitionGraph) -> bool:
    """Tell whether every node of `part` can reach its first node and back."""
    targets_by_source: dict[Node, list[Node]] = {}
    sources_by_target: dict[Node, list[Node]] = {}
    for edge in part.edges:
        targets_by_source.setdefault(edge.source, []).append(edge.target)
        sources_by_target.setdefault(edge.target, []).append(edge.source)
    first_node = part.nodes[0]
    reached_forward = _find_reached_nodes(first_node, targets_by_source)
    reached_backward = _find_reached_nodes(first_node, sources_by_target)
    part_nodes = set(part.nodes)
    return reached_forward == part_nodes and reached_backward == part_nodes


def _find_reached_nodes(
    start: Node, neighbors_by_node: dict[Node, list[Node]]
) -> set[Node]:
    """Return `start` and every node reached from it through the neighbor lists."""
    reached_nodes = {start}
    nodes_to_visit = [start]
    while nodes_to_visit:
        node = nodes_to_visit.pop()
        for neighbor in neighbors_by_node.get(node, []):
            if neighbor not in reached_nodes:
                reached_nodes.add(neighbor)
                nodes_to_visit.append(neighbor)
    return reached_nodes


def _number_edges(graph: DefinitionGraph, edges: list[Edge]) -> list[tuple[int, int]]:
    """Return each edge as the positions of its source and target in nodes.tsv."""
    number_by_node = {}
    for number, node in enumerate(graph.nodes):
        number_by_node[node] = number
    number_pairs = []
    for edge in edges:
        number_pairs.append((number_by_node[edge.source], number_by_node[edge.target]))
    return number_pairs


def _number_edges_between_groups(
    graph: DefinitionGraph, component_by_node: dict[Node, int], component_count: int
) -> list[tuple[int, int]]:
    """Draw each component together into one node; return the edges between groups.

    Group i is component i; every node in no component is a group of its
    own, numbered after the components. Edges inside a group are dropped.
    """
    group_by_node = {}
    for number, node in enumerate(graph.nodes):
        if node in component_by_node:
            group_by_node[node] = component_by_node[node]
        else:
            group_by_node[node] = component_count + number
    group_pairs = []
    for edge in graph.edges:
        source_group = group_by_node[edge.source]
        target_group = group_by_node[edge.target]
        if source_group != target_group:
            group_pairs.append((source_group, target_group))
    return group_pairs


def _has_cycle(number_pairs: list[tuple[int, int]]) -> bool:
    """Tell whether some edges, given as number pairs, form a cycle.

    Nodes that no edge enters are taken away, again and again; the edges
    form a cycle exactly when some node is never taken away.
    """
    in_counts: dict[int, int] = {}
    targets_by_source: dict[int, list[int]] = {}
    for source, target in number_pairs:
        in_counts.setdefault(source, 0)
        in_counts[target] = in_counts.get(target, 0) + 1
        targets_by_source.setdefault(source, []).append(target)
    numbers_to_take = []
    for number, in_count in in_counts.items():
        if in_count == 0:
            numbers_to_take.append(number)
    taken_count = 0
    while numbers_to_take:
        number = numbers_to_take.pop()
        taken_count += 1
        for target in targets_by_source.get(number, []):
            in_counts[target] -= 1
            if in_counts[target] == 0:
                numbers_to_take.append(target)
    return taken_count < len(in_counts)


def _check_component_order(
    graph: DefinitionGraph, components: tuple[DefinitionGraph, ...]
) -> None:
    """Raise ValueError unless the components are largest first, then by first node."""
    number_by_node = {}
    for number, node in enumerate(graph.nodes):
        number_by_node[node] = number
    previous_key: tuple[int, int] | None = None
    for component_number, component in enumerate(components):
        key = (-len(component.nodes), number_by_node[component.nodes[0]])
        if previous_key is not None and not previous_key < key:
            graph_path = format_graph_path(graph.graph_id)
            message = f"{graph_path}: component {component_number} is out of order"
            raise ValueError(message)
        previous_key = key
