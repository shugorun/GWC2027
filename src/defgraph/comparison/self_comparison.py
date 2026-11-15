"""The self comparison of a graph, which divides the preservation index.

Nothing here reads or writes a file (docs/comparison.md §3). A self
comparison compares a graph with itself: by synsets, a node's
translations are the nodes with a sense in one of its synsets, itself
included, so its translation share is at least its grounding share and is
spread over its synonyms. Its preservation index is therefore below 1, and
says how far a target graph can agree with any source when translations
are found through synsets; the normalized preservation index of a
comparison is its preservation index divided by this one. By the same
headword, translation share and grounding share are equal and the index
is 1.

Both sides of a self comparison are the same drawn sets, so the Monte
Carlo error draws the batches once and uses the draw on both sides. The
index is also computed with the grounding shares from the first half of
the runs and the translation shares from the second half, whose noise is
not shared; the difference from the index of all runs shows how far the
shared noise of one set of runs moves it, though each half also has half
the runs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from defgraph.comparison.analysis import (
    SourceShares,
    TargetNone,
    find_grounding_shares,
    find_point_shares,
    is_index_defined,
)
from defgraph.comparison.directions import (
    CELL_RULE_ANALYSES,
    MAIN_COMPARISON,
    PWN_HEADWORD_TRANSLATION,
    SAME_HEADWORD_TRANSLATION,
    SYNSET_TRANSLATION,
    CoreSnapshots,
    Direction,
    Language,
    PreparedAnalysis,
    list_analyses,
    make_direction,
    make_language,
    prepare_analysis,
)
from defgraph.comparison.overlap import (
    find_largest_overlap,
    find_overlap,
    find_preservation_index,
    find_shuffle_mean,
)
from defgraph.comparison.resampling import draw_batch_picks, find_picked_mean
from defgraph.comparison.translation_shares import find_translation_shares
from defgraph.graph.types import GraphId, Sense

# The name of a self comparison's one direction: its two directions are the
# same computation.
SELF_DIRECTION = "self"
# The PWN graph whose senses a Wiktionary node takes, as in the
# comparisons between Wiktionary and the other graphs
# (directions.PWN_SENSE_GRAPHS).
PWN_SENSE_GRAPH = GraphId("pwn", "shared", "L1")
# A standard deviation needs at least two values.
MIN_RESAMPLE_COUNT = 2
# Two halves need at least one run each.
MIN_RUN_COUNT = 2
# The analyses of a self comparison: every one that a normalized
# preservation index divides, the comparisons' own and the cell rules.
SELF_ANALYSES = (*list_analyses(MAIN_COMPARISON, "penalty_8"), *CELL_RULE_ANALYSES)


@dataclass(frozen=True, slots=True)
class PointMeasures:
    """The overlap, its mean and largest value over shuffles, and the index.

    preservation_index is None when no shuffle can rise above the mean.
    """

    overlap: float
    shuffle_mean: float
    largest_overlap: float
    preservation_index: float | None


@dataclass(frozen=True, slots=True)
class SelfComparisonRow:
    """Every number of one analysis of a self comparison, as written.

    monte_carlo_error is None when the index is not defined in every
    resample.
    """

    translation_kind: str
    analysis: str
    band_count: int
    source_node_count: int
    cell_count: int
    measures: PointMeasures
    monte_carlo_error: float | None


@dataclass(frozen=True, slots=True)
class SplitHalvesRow:
    """The index of one analysis from all runs and between the two halves.

    Either index is None when it is not defined.
    """

    translation_kind: str
    analysis: str
    band_count: int
    preservation_index: float | None
    split_index: float | None


def list_self_translation_kinds(graph_id: GraphId) -> tuple[str, ...]:
    """Return the rules of translation a graph is compared with itself by.

    Parameters
    ----------
    graph_id
        The graph.

    Returns
    -------
    tuple[str, ...]
        The rule by synsets that the comparisons into this graph use
        (through PWN headwords for Wiktionary), then, for an English graph,
        the same headword, whose index is 1 and serves as a check.
    """
    if graph_id.dictionary == "jwn":
        return (SYNSET_TRANSLATION,)
    if graph_id.dictionary == "wkt":
        return (PWN_HEADWORD_TRANSLATION, SAME_HEADWORD_TRANSLATION)
    return (SYNSET_TRANSLATION, SAME_HEADWORD_TRANSLATION)


def make_self_direction(
    language: Language, translation_kind: str, pwn_senses: tuple[Sense, ...]
) -> Direction:
    """Return the graph's direction to itself.

    Parameters
    ----------
    language
        The graph and its grounding share.
    translation_kind
        One of list_self_translation_kinds for the graph.
    pwn_senses
        The senses of PWN_SENSE_GRAPH, which a Wiktionary graph's nodes
        take through PWN headwords; unused for the other rules.

    Returns
    -------
    Direction
        The direction named SELF_DIRECTION, whose source and target are the
        same language.
    """
    return make_direction(
        SELF_DIRECTION, language, language, translation_kind, pwn_senses
    )


def find_point_measures(
    grounding_shares: npt.NDArray[np.float64],
    translation_shares: npt.NDArray[np.float64],
    cells: list[list[int]],
) -> PointMeasures:
    """Return the overlap, its exact mean and largest value, and the index.

    Parameters
    ----------
    grounding_shares
        The grounding share of each source node.
    translation_shares
        The translation share of each source node.
    cells
        The positions of the nodes of each shuffle cell.

    Returns
    -------
    PointMeasures
        The measures; the index is None when no shuffle can rise above the
        mean.
    """
    overlap = find_overlap(grounding_shares, translation_shares)
    shuffle_mean = find_shuffle_mean(grounding_shares, translation_shares, cells)
    largest = find_largest_overlap(grounding_shares, translation_shares, cells)
    index = None
    if is_index_defined(shuffle_mean, largest):
        index = find_preservation_index(overlap, shuffle_mean, largest)
    return PointMeasures(overlap, shuffle_mean, largest, index)


def find_self_monte_carlo_error(
    source: SourceShares,
    target: TargetNone,
    cells: list[list[int]],
    resample_count: int,
    generator: random.Random,
) -> float | None:
    """Return the Monte Carlo error of a self comparison's index.

    Parameters
    ----------
    source
        Where each source node's grounding share comes from.
    target
        Where each source node's translation share comes from: the same
        language's batches, so its units match the source's.
    cells
        The positions of the nodes of each shuffle cell.
    resample_count
        The number of resamples, at least 2.
    generator
        The random generator of the resampling; each resample draws the
        batches once and uses the draw on both sides.

    Returns
    -------
    float | None
        The standard deviation of the index over the resamples, or None
        when the index is not defined in every resample.

    Raises
    ------
    ValueError
        If resample_count is below 2.
    """
    if resample_count < MIN_RESAMPLE_COUNT:
        message = f"at least 2 resamples are needed, not {resample_count}"
        raise ValueError(message)
    indexes = []
    for _ in range(resample_count):
        picks = draw_batch_picks(source.core_units, generator)
        core_means = find_picked_mean(source.core_units, picks)
        grounding_shares = find_grounding_shares(source, core_means)
        core_none = find_picked_mean(target.core_units, picks)
        translation_shares = find_translation_shares(core_none, target.exact_none)
        measures = find_point_measures(grounding_shares, translation_shares, cells)
        if measures.preservation_index is not None:
            indexes.append(measures.preservation_index)
    if len(indexes) < resample_count:
        return None
    return float(np.std(indexes, ddof=1))


def measure_prepared_analysis(prepared: PreparedAnalysis) -> PointMeasures:
    """Return the point measures of a prepared analysis, from all batches.

    Parameters
    ----------
    prepared
        The analysis's nodes, cells and the inputs of their shares.

    Returns
    -------
    PointMeasures
        The overlap, its exact mean and largest value, and the index.
    """
    grounding_shares, translation_shares = find_point_shares(
        prepared.source, prepared.target
    )
    return find_point_measures(grounding_shares, translation_shares, prepared.cells)


def split_language(
    language: Language, size_penalty: int | None
) -> tuple[Language, Language]:
    """Return the language twice: from the first half of its runs, and the second.

    Parameters
    ----------
    language
        The graph and its grounding share, from all runs.
    size_penalty
        The size penalty of the grounding share, or None for the
        random-order share; the exact shares outside the Core need it.

    Returns
    -------
    tuple[Language, Language]
        The language whose Core batches come from runs 1 to n/2, and the one
        whose batches come from runs n/2 + 1 to n.

    Raises
    ------
    ValueError
        If the number of runs is odd or below 2.
    """
    runs = language.snapshots.packed_runs
    if len(runs) < MIN_RUN_COUNT or len(runs) % 2 != 0:
        message = f"{len(runs)} runs cannot be cut into two halves"
        raise ValueError(message)
    half = len(runs) // 2
    halves = []
    for half_runs in (runs[:half], runs[half:]):
        snapshots = CoreSnapshots(
            packed_runs=list(half_runs),
            batches_per_run=language.snapshots.batches_per_run,
            is_pooled=language.snapshots.is_pooled,
        )
        halves.append(
            make_language(language.graph, language.senses, size_penalty, snapshots)
        )
    return halves[0], halves[1]


def measure_self_comparison(
    direction: Direction,
    translation_kind: str,
    analysis: tuple[str, int],
    resample_count: int,
    generator: random.Random,
) -> SelfComparisonRow:
    """Run one analysis of a self comparison.

    Parameters
    ----------
    direction
        The graph's direction to itself (make_self_direction).
    translation_kind
        The rule of translation it was made by, for the output.
    analysis
        (analysis kind, number of bands).
    resample_count
        The number of resamples of the Monte Carlo error, at least 2.
    generator
        The random generator of the resampling.

    Returns
    -------
    SelfComparisonRow
        The node and cell counts, the point measures and the Monte Carlo
        error of the index.
    """
    kind, band_count = analysis
    prepared = prepare_analysis(direction, kind, band_count)
    error = find_self_monte_carlo_error(
        prepared.source, prepared.target, prepared.cells, resample_count, generator
    )
    return SelfComparisonRow(
        translation_kind=translation_kind,
        analysis=kind,
        band_count=band_count,
        source_node_count=len(prepared.kept),
        cell_count=len(prepared.cells),
        measures=measure_prepared_analysis(prepared),
        monte_carlo_error=error,
    )


def measure_split_halves(
    split_direction: Direction, analysis: tuple[str, int]
) -> PointMeasures:
    """Return the point measures of one analysis between the two halves of the runs.

    Parameters
    ----------
    split_direction
        The direction from the language of the first half of the runs to
        that of the second half (split_language, then make_direction with
        SELF_DIRECTION).
    analysis
        (analysis kind, number of bands).

    Returns
    -------
    PointMeasures
        The measures with grounding shares from the first half and
        translation shares from the second.
    """
    kind, band_count = analysis
    return measure_prepared_analysis(
        prepare_analysis(split_direction, kind, band_count)
    )
