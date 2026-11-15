"""Slow, plain answers for small graphs, to test the fast code against.

Each function follows a definition of docs/kernel_and_core.md,
docs/grounding.md or docs/comparison.md word for word, by walking from
every node along every edge or by trying every set of nodes, so it is far
too slow for the real graphs but easy to trust.
"""


def find_reachable_nodes(graph, start):
    """Return the nodes that can be reached from `start` along one edge or more."""
    targets_by_source = {}
    for edge in graph.edges:
        targets_by_source.setdefault(edge.source, []).append(edge.target)
    reached_nodes = set()
    nodes_to_visit = list(targets_by_source.get(start, []))
    while nodes_to_visit:
        node = nodes_to_visit.pop()
        if node not in reached_nodes:
            reached_nodes.add(node)
            nodes_to_visit.extend(targets_by_source.get(node, []))
    return reached_nodes


def find_cycle_nodes(graph):
    """Return the nodes on a cycle: those that can reach themselves."""
    cycle_nodes = set()
    for node in graph.nodes:
        if node in find_reachable_nodes(graph, node):
            cycle_nodes.add(node)
    return cycle_nodes


def find_kernel_nodes(graph):
    """Return the nodes from which a cycle can be reached (a node on one counts)."""
    cycle_nodes = find_cycle_nodes(graph)
    kernel_nodes = set()
    for node in graph.nodes:
        reachable_nodes = find_reachable_nodes(graph, node)
        if node in cycle_nodes or reachable_nodes & cycle_nodes:
            kernel_nodes.add(node)
    return kernel_nodes


def find_component_node_sets(graph):
    """Return the components with a cycle, each as a frozenset of its nodes.

    Two nodes are in one component when each can reach the other.
    """
    component_node_sets = set()
    for node in find_cycle_nodes(graph):
        component_nodes = {node}
        for other_node in find_reachable_nodes(graph, node):
            if node in find_reachable_nodes(graph, other_node):
                component_nodes.add(other_node)
        component_node_sets.add(frozenset(component_nodes))
    return component_node_sets


def has_cycle_without(graph, removed_nodes):
    """Tell whether the graph without `removed_nodes` holds a cycle.

    A cycle is left when some node left can reach itself through nodes left.
    """
    targets_by_source = {}
    for edge in graph.edges:
        if edge.source in removed_nodes or edge.target in removed_nodes:
            continue
        targets_by_source.setdefault(edge.source, []).append(edge.target)
    for node in graph.nodes:
        if node in removed_nodes:
            continue
        reached_nodes = set()
        nodes_to_visit = list(targets_by_source.get(node, []))
        while nodes_to_visit:
            reached_node = nodes_to_visit.pop()
            if reached_node not in reached_nodes:
                reached_nodes.add(reached_node)
                nodes_to_visit.extend(targets_by_source.get(reached_node, []))
        if node in reached_nodes:
            return True
    return False


def find_grounding_node_sets(graph):
    """Return every grounding set of `graph`, each as a frozenset of its nodes.

    Every one of the 2^n sets of nodes is tried: it is a grounding set when
    the graph without it holds no cycle.
    """
    grounding_node_sets = set()
    for node_set in list_node_sets(graph):
        if not has_cycle_without(graph, node_set):
            grounding_node_sets.add(node_set)
    return grounding_node_sets


def list_node_sets(graph):
    """Return every set of nodes of `graph`, each as a frozenset."""
    nodes = list(graph.nodes)
    node_sets = []
    for mask in range(1 << len(nodes)):
        node_set = set()
        for number, node in enumerate(nodes):
            if mask >> number & 1:
                node_set.add(node)
        node_sets.append(frozenset(node_set))
    return node_sets
