# Kernel and Core

This file describes what is computed from a definition graph before the
grounding shares: the Kernel, the strongly connected components that hold
a cycle, and the Core (paper Section 3.1 and Table 2). The steps after it
rely on what this file says and on nothing else. The code is in
`src/defgraph/kernel/`, and the graphs are those of
[the graph format](graph_format.md).

## 1. What is computed

An edge h → w says that h is used to define w (graph format §1).

- The **Kernel** is what remains of a graph after removing, again and
  again, every node that has no edge out to a remaining node, with the
  edges between the nodes that remain. Its nodes are exactly the nodes from
  which a cycle can be reached along edges. This is the Kernel of Blondin
  Massé et al. (2008) and Vincent-Lamarre et al. (2016). A node with no
  edge in stays in it when a cycle can be reached from it.
- A **component** is a strongly connected component. A component of one
  node holds no cycle, since no graph has a self-loop; a component of two
  or more nodes always does. Every cycle lies inside one component, so
  the later stages can break the cycles of each component on its own, and
  the nodes outside these components need nothing. Every component with a
  cycle lies inside the Kernel.
- The **Core** is the largest component. Vincent-Lamarre et al. (2016)
  define it formally as the union of the Kernel's components that no edge
  from outside enters, expecting the largest component to be the only
  one. That definition breaks on two words: if the definitions of
  腰掛ける and 着席 mention only each other, the two form a component that
  no edge from outside enters; if 着席 is also used to define a word of
  the largest component, an edge from outside enters the largest
  component, and it drops out of the union. The largest component is
  what they report as the Core, so it is taken here directly.

## 2. Order and numbers

- The Kernel is a `DefinitionGraph` with the graph's `GraphId`, its nodes
  and edges in the order of `nodes.tsv` and `edges.tsv` (graph format §6).
- The components with a cycle are numbered from 0, largest first. Of two
  components of the same size, the one that holds the node coming first in
  `nodes.tsv` comes first. Each is a `DefinitionGraph` with the graph's
  `GraphId`: its nodes, and the edges between them, in file order.
- The Core is component 0.

## 3. Errors

- A graph without a cycle has no Kernel and no Core: computing either
  raises ValueError, since a part of a graph needs a node and an edge
  (graph format §6).
- When components 0 and 1 have the same size, no single component is the
  largest. Choosing the Core then raises ValueError instead of picking
  one.

## 4. In memory

`src/defgraph/kernel/` turns this file into code:

- `kernel.py`: `find_kernel`, and `select_part`, which keeps some nodes of
  a graph with the edges between them.
- `components.py`: `find_components`, `choose_core` and `find_core`.
- `checks.py`: `check_kernel` and `check_components`, which test an answer
  without the method that found it. A Kernel passes when each of its nodes
  has an edge out to another of its nodes, no edge enters it from outside,
  and the nodes outside it hold no cycle. Components pass when each is
  strongly connected, and the graph with each component drawn together
  into one node has no cycle. Both also check the edges and the order of
  §2.

The later stages read the graph with `read_graph` and call these functions;
they never read the files of §5. The Kernel and the components take a few
seconds to compute, and computing them again means that no stage can read
an answer made from another graph or by older code.

## 5. Files

`scripts/graphs/04_find_kernel_and_core.py` checks its answer with `checks.py` and
then writes, for one graph, into `data/results/kernel_and_core/<graph>/`:

| File | Columns | One row | Rows sorted by |
|---|---|---|---|
| `kernel_nodes.tsv` | lemma, pos | a node of the Kernel | pos, lemma |
| `components.tsv` | component, lemma, pos | a node of a component with a cycle | component, pos, lemma |
| `sizes.tsv` | name, value | one count of the graph, its Kernel or its components (`src/defgraph/kernel/sizes.py`) | the fields of `GraphSizes` |

- The files follow the text rules of graph format §2 and the form of its
  §3: UTF-8 without a BOM, the column names on the first line, values
  separated by tabs, every line ending in CRLF, numbers without a sign or
  leading zeros.
- The run record `find_kernel_and_core.run.json` holds, under `inputs`,
  the SHA-256 of each of the five graph files, copied from the graph's
  manifest and named like `jwn/all/L1/edges.tsv`.
- The script deletes the run record first and writes it last, so the files
  of a folder belong together only when the run record is there.
- The files are for the reports and for people to read: the sizes of the
  Kernel and the Core in the paper come from them.
