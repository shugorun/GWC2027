"""Write the counts of one graph (docs/preprocessing.md §7).

They go to data/results/build_graph/<graph>/, outside the graph folder:

- counts.tsv: name, value; one row per event name, sorted by name;
- fallbacks.tsv: kind, form, lemma, pos, count; one row per fallback
  event name (kind), form and headword reached, sorted by every column;
- unmatched.tsv: reason, form, upos, count; one row per unmatched event
  name (reason), first key tried and UPOS, sorted by every column.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from defgraph.build_graph.graphs import GraphCounts
from defgraph.common.file_io import write_tsv

COUNTS_FILE = "counts.tsv"
COUNTS_HEADER = ("name", "value")
FALLBACKS_FILE = "fallbacks.tsv"
FALLBACKS_HEADER = ("kind", "form", "lemma", "pos", "count")
UNMATCHED_FILE = "unmatched.tsv"
UNMATCHED_HEADER = ("reason", "form", "upos", "count")


def make_detail_rows(details: Counter[tuple[str, str, str, str]]) -> list[list[str]]:
    """Turn counted fallbacks into rows of fallbacks.tsv.

    Parameters
    ----------
    details
        (name, form, lemma, pos) -> count.

    Returns
    -------
    list[list[str]]
        One row per key, sorted by name, form, lemma and pos.
    """
    rows = []
    for name, form, lemma, pos in sorted(details):
        count = details[(name, form, lemma, pos)]
        rows.append([name, form, lemma, pos, str(count)])
    return rows


def make_unmatched_rows(details: Counter[tuple[str, str, str, str]]) -> list[list[str]]:
    """Turn counted unmatched tokens into rows of unmatched.tsv.

    Parameters
    ----------
    details
        (name, form, "", UPOS) -> count, as unmatched events hold them.

    Returns
    -------
    list[list[str]]
        One row per key, sorted by name, form and UPOS.
    """
    rows = []
    for name, form, lemma, upos in sorted(details):
        count = details[(name, form, lemma, upos)]
        rows.append([name, form, upos, str(count)])
    return rows


def write_counts(out_dir: Path, counts: Counter[str]) -> None:
    """Write counts.tsv: one row per name, sorted by name.

    Parameters
    ----------
    out_dir
        The folder under data/results/build_graph. It is made if it is
        missing.
    counts
        Name -> count.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    count_rows = []
    for name in sorted(counts):
        count_rows.append([name, str(counts[name])])
    write_tsv(out_dir / COUNTS_FILE, COUNTS_HEADER, count_rows)


def write_graph_counts(out_dir: Path, graph_counts: GraphCounts) -> None:
    """Write counts.tsv, fallbacks.tsv and unmatched.tsv.

    Parameters
    ----------
    out_dir
        The graph's folder under data/results/build_graph. It is made if it
        is missing.
    graph_counts
        The graph's counts.
    """
    write_counts(out_dir, graph_counts.counts)
    fallback_rows = make_detail_rows(graph_counts.fallbacks)
    write_tsv(out_dir / FALLBACKS_FILE, FALLBACKS_HEADER, fallback_rows)
    unmatched_rows = make_unmatched_rows(graph_counts.unmatched)
    write_tsv(out_dir / UNMATCHED_FILE, UNMATCHED_HEADER, unmatched_rows)
