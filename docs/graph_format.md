# Graph format

This file describes the definition graphs (the dictionary graphs of the
paper, Section 3.1) that the preprocessing writes and every later step
(Kernel, Core, grounding shares, the comparisons) reads. The later steps
rely on what this file says and on nothing else; in particular they do
not depend on how the preprocessing finds its mentions. The code that
reads and checks the files is in `src/defgraph/graph/`.

## 1. The graph

- A **node** `Node(lemma, pos)` is a headword of the dictionary, with the
  senses that the graph's sense selection keeps. `pos` is `n`, `v`, `a` or
  `r`. The Wiktionary preprocessing keeps the senses whose part of speech
  it maps to one of these four, and counts the others. It also drops, and
  counts, the senses that only point to another form of a word (the
  form-of and alt-of senses of wiktextract, such as "plural of dog" or
  "Alternative form of color"): they are notes on inflection and
  spelling, not definitions, and would add many edges to the headwords
  they point to.
- The **senses** of a graph are the (headword, synset) pairs its sense
  selection keeps. In PWN and JWN a synset is named `<offset>-<pos>`,
  such as `02084071-n`.
- Wiktionary has no synsets. Its preprocessing numbers the senses it keeps
  and gives the k-th sense a synset of its own, named `<k>-<pos>` with k
  written as eight digits, such as `00000042-n`. The name has the form of
  a WordNet synset, but its number counts senses and is no offset. So
  every Wiktionary synset has exactly one sense; its name says nothing
  about the PWN synset of the same name, and no stage matches the
  synsets of Wiktionary with those of PWN or JWN.
- The **definition** of a synset is made of **segments**. A segment keeps
  the number the dictionary gives it: the `sid` of its `synset_def` row in
  `wnjpn.db`, the Japanese rows for JWN and the English rows for PWN.
  Numbers may have gaps. A segment of a JWN graph and the segment with the
  same synset and number in a PWN graph are a definition part and its
  translation. A Wiktionary sense has one segment, numbered 0: its
  definition. Every synset of a sense has at least one segment.
- A **mention** is a span of one segment that stands for one headword.
  Two mentions of one segment never share a character, so a span stands
  for one headword only; mentions may touch.
- In a graph whose sense selection is not `all`, the mentions are those of
  the `all` graph of the same dictionary and multi-token matching that
  fall in one of its segments and stand for one of its nodes. The text is
  read the same way whatever senses are kept.
- The Wiktionary sense selections `pwn_all` and `pwn_shared` keep every
  sense of `wkt/all` whose headword is a node of `pwn/all` or of
  `pwn/shared` respectively, with the same multi-token matching: the same
  lemma and part of speech, character for character (§2).
- An **edge** `Edge(source, target)` says that `source` is used to define
  `target`:

  edges = { (h, w) | h is mentioned in a segment of synset S, (w, S) is a
  sense, and h ≠ w }

  - A self-reference (h = w) is never an edge: it would be a cycle of one
    node and force that node into every minimum grounding set. It stays in
    the mentions, so later stages can count it. No graph has a self-loop.
  - The edges are a set: an edge says nothing about how often the source
    is mentioned. Count the mentions for that.

## 2. Text

- In the WordNets no character is changed: there is no Unicode
  normalization and no case or width folding. Their preprocessing
  changes a definition in two ways only: it strips whitespace at both
  ends of a segment, and it restores the XML character entities
  (`&amp;`, `&lt;`, `&gt;`) left in `wnjpn.db`. A PWN lemma is written
  as in PWN's `index.*` files.
- Wiktionary is the exception in two ways. Its lemmas are respelled as
  the next rule says. Its preprocessing changes a definition in three
  ways only, each counted (docs/wiktionary.md §4): it drops every double
  quote, turns every other character that the last rule of this section
  forbids into a space, and strips whitespace at both ends.
- A Wiktionary lemma is written the way PWN writes its lemmas, which have
  no capital letter, no accent and no space. `make_pwn_style_lemma` in
  `types.py` lowercases the title of an entry, removes the combining
  marks of its canonical decomposition (`café` becomes `cafe`) and
  writes `_` for each space (`hot dog` becomes `hot_dog`), so that a
  headword of both dictionaries has one spelling. Titles that become the
  same lemma, such as `US` and `us` or `résumé` and `resume`, give one
  headword, and the preprocessing counts them.
- Two nodes are the same only when their lemmas and parts of speech are
  the same character for character, so `ＣＤ`, `CD` and `cd` are three
  lemmas.
- Positions count Unicode code points, as Python's `str` does: `start` is
  the first character of a span, `end` the one after its last, and
  `surface` is `segment[start:end]`. A character outside the Basic
  Multilingual Plane, such as 𠮟, counts as one.
- A lemma, a segment and a surface are never empty and never begin or end
  with whitespace.
- No value holds a tab, a carriage return, a line feed, a double quote or
  any other control character (U+0000–U+001F, U+007F–U+009F, U+2028,
  U+2029). The files are therefore never quoted: a line split at its tabs
  gives its values.

## 3. Files

Each graph has its own graph folder, holding only what the preprocessing
writes for it: the five files below, the manifest `graph.json`, and the
run record of the script that wrote them. Every file is read and written
through `src/defgraph/graph/graph_io.py`. The preprocessing (stage
`build_graph`) and the later stages write their other results elsewhere,
under `data/results/<stage>/<graph>/`, where `<graph>` is the graph's path
such as `jwn/all/L1` (§5).

| File | Columns | One row | Rows sorted by |
|---|---|---|---|
| `nodes.tsv` | lemma, pos | a node | pos, lemma |
| `edges.tsv` | source_lemma, source_pos, target_lemma, target_pos | an edge | source_pos, source_lemma, target_pos, target_lemma |
| `senses.tsv` | lemma, pos, synset | a sense | pos, lemma, synset |
| `segments.tsv` | synset, segment_index, segment | a segment | synset, segment_index |
| `mentions.tsv` | synset, segment_index, start, end, surface, lemma, pos | a mention | synset, segment_index, start |

- `segment_index` is the segment's number (§1). In `mentions.tsv`,
  `start` and `end` are positions in that segment (§2), and `lemma` and
  `pos` name the headword mentioned.
- Every file is UTF-8 without a BOM, with the column names above on its
  first line, values separated by tabs and every line ending in CRLF. A
  number is written without a sign or leading zeros. Text sorts by code
  point and numbers as numbers, and every row comes strictly after the one
  before it, so no row repeats.

The manifest `graph.json` says what the folder holds and that it passed
its checks:

```json
{
  "format_version": 1,
  "graph": "jwn/all/L1",
  "run_record": "build_graph.run.json",
  "files": {
    "edges.tsv": {"rows": 773114, "sha256": "..."},
    "...": "one entry for each of the five files"
  }
}
```

- When a graph is written again, its manifest is deleted first and written
  last, only after every check of §4 that concerns the graph has passed.
- A reader refuses a folder whose manifest is missing or has another
  `format_version` or `graph`, and a folder that holds any other file. It
  opens only the files it reads (`read_graph` reads no mention), and
  refuses each of them whose row count or SHA-256 differs from the
  manifest's.
- `run_record` names the run record in the folder, spelled exactly as the
  folder lists it, and never one of the five files or `graph.json`. A
  reader refuses a manifest whose run record is not there, and one without
  the key `run_record`. Only the small graphs written by hand for the tests
  have none (`null`).
- A later stage copies the manifest's SHA-256 values into its own run
  record, so every result can be traced to the exact graph files.

## 4. What always holds

Each property has a name, which the checks report.

**Each file**, checked while it is read; reading stops at the first break
and names the file and line:

- `file-1` UTF-8 without a BOM, every line ending in CRLF.
- `file-2` The first line is the header of §3 exactly.
- `file-3` Every row has as many values as the header.
- `file-4` Every value has its form: a part of speech, a synset name, a
  number, or text that follows §2.
- `file-5` Every row comes strictly after the one before it (§3).
- `file-6` The file has at least one row.

**Each record and each `DefinitionGraph`**, checked when it is made:

- `record-1` The part of speech of a sense's synset is that of its node.
- `record-2` An edge's source is not its target.
- `record-3` A mention has 0 ≤ start < end, and its surface has end − start
  characters.
- `record-4` Both ends of every edge of a `DefinitionGraph` are among its
  nodes.

**One graph**, checked by `check_graph`:

- `graph-1` The nodes are exactly the headwords of the senses. Nodes without
  edges are included: every share of headwords is counted over
  `nodes.tsv`.
- `graph-2` The synsets of the senses are exactly the synsets of the
  segments.
- `graph-3` Every mention is in a segment, with end ≤ the segment's length
  and surface = segment[start:end], and stands for a node.
- `graph-4` No two mentions of one segment share a character.
- `graph-5` The edges are exactly those that the formula of §1 gives from
  the senses and the mentions.
- `graph-6` In a Wiktionary graph, every synset has exactly one sense.
- `graph-7` In a Wiktionary graph, every lemma is spelled as §2 says:
  `make_pwn_style_lemma` leaves it as it is.

**Across graphs**, checked by the functions of `checks.py` that compare
graphs:

- `across-1` The L0 and L1 graph of one dictionary and sense selection
  have the same nodes, senses and segments.
- `across-2` A graph's senses are among those of the `all` graph of the
  same dictionary and multi-token matching.
- `across-3` Its segments are those of the `all` graph for its synsets.
- `across-4` Its mentions are those that §1 gives from the `all` graph.
- `across-5` `pwn/first` has the nodes of `pwn/all`, each with one sense.
- `across-6` The senses of `pwn/shared` are the senses of `pwn/all` whose
  synset has a sense in `jwn/all`.
- `across-7` Every synset of `jwn/all` is a synset of `pwn/all`.
- `across-8` The senses of `wkt/pwn_all` and `wkt/pwn_shared` are the
  senses of `wkt/all` whose headword is a node of `pwn/all` and of
  `pwn/shared` respectively, with the same multi-token matching.

**The program**: the same input, code, package versions and data versions
(dictionaries, Sudachi dictionary, Stanza models) give the same bytes on
the same platform with the recorded number of torch threads, whatever
`PYTHONHASHSEED` is. The run record names those versions, and the
tests run every writer twice in separate processes to check it.

## 5. Folders

A graph folder is `data/processed/<dictionary>/<sense selection>/<L0 or L1>`,
and the graph's path is the part after `data/processed/`, such as
`jwn/all/L1`. L0 and L1 are the two settings of multi-token matching.
There are sixteen graphs: the ten of the two WordNets, which
`scripts/graphs/02_build_graph.py` builds, and the six of Wiktionary, which the
Wiktionary preprocessing builds.

| Folder | Dictionary | Senses kept |
|---|---|---|
| `jwn/all/` | JWN 1.1 | every Japanese sense |
| `jwn/checked/` | JWN 1.1 | the checked senses only; a headword without one is no node |
| `pwn/all/` | PWN 3.0 | every sense |
| `pwn/first/` | PWN 3.0 | the first sense of each headword |
| `pwn/shared/` | PWN 3.0 | the senses whose synset has a sense in `jwn/all`; a headword without one is no node |
| `wkt/all/` | English Wiktionary | every sense that the preprocessing keeps (§1) |
| `wkt/pwn_all/` | English Wiktionary | every sense of the headwords that are nodes of `pwn/all` |
| `wkt/pwn_shared/` | English Wiktionary | every sense of the headwords that are nodes of `pwn/shared` |

## 6. In memory

`src/defgraph/graph/` turns this file into code that every stage shares:

- `types.py`: the records `Node`, `Edge`, `Sense`, `Segment` and `Mention`,
  which check their own values when they are made (§4, `record-1` to
  `record-3` and the forms of `file-4`); the spelling of Wiktionary
  lemmas (§2); `GraphId` and the sixteen graphs;
  `DefinitionGraph` (a graph's nodes and edges, which checks `record-4`)
  and `GraphParts` (all five files). Records are held in tuples in file
  order, never in sets, so that the order in which code meets them, and
  so every random draw and every output, is the same on every run. A part
  of a graph, such as its Kernel, is held as a `DefinitionGraph` with the
  graph's `GraphId`, its nodes and edges still in file order. Like a
  graph, it needs a node and an edge, so an empty Kernel raises
  ValueError instead of passing on. Nodes without an edge between them,
  such as a strongly connected component of one node, are held as a tuple
  of nodes in file order.
- `rules.py`: the formula of §1, the self-reference mentions, the rule of
  §1 for graphs whose sense selection is not `all`, and `index_graph`. Its
  node numbers are positions in `nodes.tsv`, and its lists of neighbors
  are sorted by number, so every stage counts nodes the same way.
- `checks.py`: the checks of §4 for one graph and across graphs. Each
  returns, for every property broken, how many records break it and the
  first few of them.
- `graph_io.py`: reading and writing. `read_graph` reads only the nodes
  and edges, which most later stages need; the senses, segments and
  mentions, which can run to millions of rows, are read on their own.
